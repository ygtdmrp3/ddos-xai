"""G2.9: karar → SHAP gerekçesi → kural metni (Part 2 prototipi; kurallar çalıştırılmaz).

Dağıtılan model test gününün akışlarına karar verir. 'Saldırı' denen akışlar için en etkili üç
özniteliğin SHAP katkısı hesaplanır (FR-4) ve kural anahtarı seçilir (FR-8): UDP akışı bilinen bir
yansıtma hizmetinin portundan geliyorsa protokol + kaynak port ve hız sınırı, değilse kaynak IP.
Kaynak IP kuralları süreli bir ipset kümesine yazılır; süre dolunca kural düşer (FR-5).

Bir anahtarın kurala dönüşmesi için gereken kanıt (en az `min_flags` karar ve o anahtarın akışları
içinde 'saldırı' payı en az `min_share`) bir ayardır. Test gününün akışları zaman sırasıyla oynatılır;
kural etkinken gelen akışlar düşer. Her ayar için saldırı ve normal akışların ne kadarının düştüğü
ölçülür. Etiketler yalnız bu ölçümde kullanılır; kurallar etiket görmez.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from .data import schema
from .experiment import best_params, prepare_data, write_run_files
from .models.zoo import make_pipeline
from .studies import _out_dir, deployed_model

log = logging.getLogger(__name__)
REFLECTION_PORTS = {53: "DNS", 123: "NTP", 161: "SNMP", 389: "LDAP", 1434: "MSSQL", 137: "NetBIOS",
                    138: "NetBIOS", 1900: "SSDP", 69: "TFTP", 111: "PortMap", 19: "Chargen", 11211: "Memcached"}
IPSET = "ddosxai_engel"


def _int(value, default=-1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def rule_key(protocol, sport, src_ip) -> tuple[str, str]:
    """FR-8: yansıtma (UDP + hizmet portu) → protokol + kaynak port; öteki her şey → kaynak IP."""
    port = _int(sport)
    if _int(protocol) == 17 and port in REFLECTION_PORTS:
        return "yansima", f"udp:{port}"
    return "kaynak_ip", str(src_ip)


def top_contributions(shap_row, values_row, names, k: int = 3) -> list[tuple[str, float, float]]:
    """'Saldırı' yönündeki (artı) en büyük k katkı: (öznitelik, değer, SHAP katkısı)."""
    shap_row = np.asarray(shap_row, dtype=float)
    out = []
    for j in np.argsort(-shap_row, kind="stable")[:k]:
        if shap_row[j] <= 0:
            break
        out.append((names[j], float(values_row[j]), float(shap_row[j])))
    return out


def simulate_blocking(ts, key, pred, min_flags: int, min_share: float, timeout: float):
    """Akışları zaman sırasıyla oynatır. Bir anahtar en az `min_flags` 'saldırı' kararı aldığında ve
    akışlarındaki 'saldırı' payı `min_share`e ulaştığında `timeout` saniyelik kural başlar. Kural
    etkinken gelen akışlar düşer; kararı verilen akışın kendisi zaten geçmiştir."""
    ts = np.asarray(ts, dtype=float)
    pred = np.asarray(pred).astype(int)
    dropped = np.zeros(len(ts), dtype=bool)
    seen, flagged = Counter(), Counter()
    until: dict = {}
    activated: list = []
    for i in np.argsort(ts, kind="stable"):
        k, t = key[i], ts[i]
        if until.get(k, -np.inf) > t:
            dropped[i] = True
            continue
        seen[k] += 1
        flagged[k] += pred[i]
        if pred[i] and flagged[k] >= min_flags and flagged[k] / seen[k] >= min_share:
            until[k] = t + timeout
            if k not in activated:
                activated.append(k)
    return dropped, activated


def _comment(top, n_flagged: int, mean_p: float, model: str) -> str:
    """iptables/ipset açıklaması: ASCII, en çok 255 karakter."""
    parts = [f"{model} n={n_flagged} p={mean_p:.2f}"] + [f"{n}={v:g} {c:+.2f}" for n, v, c in top]
    return " | ".join(parts).encode("ascii", "replace").decode()[:255]


def format_ip_rule(ip, top, n_flagged: int, mean_p: float, model: str, timeout: int) -> str:
    return f'ipset add {IPSET} {ip} timeout {int(timeout)} comment "{_comment(top, n_flagged, mean_p, model)}" -exist'


def format_reflection_rule(port: int, top, n_flagged: int, mean_p: float, model: str, rate: str) -> str:
    return (f"iptables -A FORWARD -p udp --sport {port} -m hashlimit --hashlimit-name ddosxai_{port} "
            f"--hashlimit-mode dstip --hashlimit-above {rate} "
            f'-m comment --comment "{_comment(top, n_flagged, mean_p, model)}" -j DROP')


def _shap_values(explainer, X) -> np.ndarray:
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    return values[:, :, -1] if values.ndim == 3 else values


def run_rules(cfg: dict) -> dict:
    import shap

    out = _out_dir(cfg)
    rc, seed = cfg["rules"], int(cfg["seed"])
    splits, data, columns = prepare_data(cfg)
    (X_tr, y_tr, _), (X_te, y_te, t_te) = data["train"], data["test"]
    model_name, _ = deployed_model(cfg)
    params = {**best_params(cfg).get(model_name, {}), **(cfg.get("model_params") or {}).get(model_name, {})}
    pipe = make_pipeline(model_name, cfg, params or None).fit(X_tr, y_tr)
    proba, pred = pipe.predict_proba(X_te)[:, 1], np.asarray(pipe.predict(X_te)).astype(int)
    pre, est = pipe[:-1], pipe[-1]
    names = list(pre.get_feature_names_out(list(X_te.columns)))
    explainer = shap.TreeExplainer(est)

    test = splits["test"]
    ts = (pd.to_datetime(test[schema.TIMESTAMP]) - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    keys = [rule_key(p, s, ip) for p, s, ip in zip(test["Protocol"], test["Source Port"], test["Source IP"])]
    kind = np.array([k[0] for k in keys])
    key = np.array([k[1] for k in keys], dtype=object)
    attack = np.asarray(y_te).astype(bool)
    benign_share = pd.Series(~attack).groupby(key).mean()  # yalnız değerlendirme

    rows = []
    for pol in rc["policies"]:
        dropped, activated = simulate_blocking(ts, key, pred, int(pol["min_flags"]), float(pol["min_share"]),
                                               float(rc["timeout"]))
        rows.append({"min_flags": int(pol["min_flags"]), "min_share": float(pol["min_share"]),
                     "n_rules": len(activated), "n_benign_rules": int(sum(benign_share[k] > 0.5 for k in activated)),
                     "n_reflection_rules": int(sum(str(k).startswith("udp:") for k in activated)),
                     "attack_blocked_share": float(dropped[attack].mean()),
                     "benign_blocked_share": float(dropped[~attack].mean())})
    pd.DataFrame(rows).to_csv(out / "policies.csv", index=False)

    pol = rc["policy"]
    dropped, activated = simulate_blocking(ts, key, pred, int(pol["min_flags"]), float(pol["min_share"]),
                                           float(rc["timeout"]))
    rng = np.random.default_rng(seed)
    lines = [
        "# ddos-xai G2.9 kural metni prototipi: BU DOSYA ÇALIŞTIRILMAZ (Part 2'de kurallar yalnız metin olarak üretilir).",
        f"# Model: {model_name} ({len(names)} öznitelik), karar eşiği 0,5. Anahtar (FR-8): UDP + yansıtma hizmet "
        "portu ise protokol + kaynak port ve hız sınırı, değilse kaynak IP.",
        f"# Kanıt: en az {pol['min_flags']} 'saldırı' kararı ve kaynağın akışlarında 'saldırı' payı en az "
        f"%{100 * float(pol['min_share']):g}. Süre: {int(rc['timeout'])} sn (FR-5).",
        "# Açıklama alanı (FR-4): model, karar sayısı, ortalama olasılık; en etkili üç öznitelik = ortanca değer "
        "ve ortalama SHAP katkısı (log-odds).",
        f"ipset create {IPSET} hash:ip timeout {int(rc['timeout'])} comment -exist",
        f"iptables -I FORWARD -m set --match-set {IPSET} src -j DROP",
    ]
    rule_rows = []
    for k in activated:
        mask = (key == k) & (pred == 1)
        idx = np.flatnonzero(mask)
        if len(idx) > int(rc["shap_per_rule"]):
            idx = np.sort(rng.choice(idx, int(rc["shap_per_rule"]), replace=False))
        Xs = pre.transform(X_te.iloc[idx])
        top = top_contributions(_shap_values(explainer, Xs).mean(axis=0), np.median(Xs, axis=0), names)
        n_flag, mean_p = int(mask.sum()), float(proba[mask].mean())
        if str(k).startswith("udp:"):
            line = format_reflection_rule(int(str(k)[4:]), top, n_flag, mean_p, model_name, rc["reflection_rate"])
        else:
            line = format_ip_rule(k, top, n_flag, mean_p, model_name, rc["timeout"])
        lines.append(line)
        mix = pd.Series(t_te[key == k]).value_counts().head(4).to_dict()
        rule_rows.append({"kind": "yansima" if str(k).startswith("udp:") else "kaynak_ip", "key": k,
                          "n_flows": int((key == k).sum()), "n_flagged": n_flag, "mean_p": mean_p,
                          "top3": "; ".join(f"{n}={v:g} ({c:+.2f})" for n, v, c in top),
                          "label_mix": json.dumps({str(a): int(b) for a, b in mix.items()}, ensure_ascii=False),
                          "rule": line})
    (out / "rules.txt").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rule_rows).to_csv(out / "rules.csv", index=False)

    # denetim kaydı (FR-6) örneği: 'saldırı' denen akışlardan rastgele, gerçek saldırı ve yanlış alarm ayrı
    flagged = np.flatnonzero(pred == 1)
    n_audit = int(rc["audit_sample"])
    pick = [rng.choice(group, min(len(group), size), replace=False)
            for group, size in ((flagged[attack[flagged]], n_audit * 3 // 4), (flagged[~attack[flagged]], n_audit // 4))
            if len(group)]
    pick = np.sort(np.concatenate(pick)) if pick else np.array([], dtype=int)
    with open(out / "decisions_sample.jsonl", "w", encoding="utf-8") as fh:
        if len(pick):
            Xs = pre.transform(X_te.iloc[pick])
            sv = _shap_values(explainer, Xs)
            for row, i in enumerate(pick):
                rec = test.iloc[i]
                fh.write(json.dumps({
                    "zaman": str(rec[schema.TIMESTAMP]), "kaynak": str(rec["Source IP"]),
                    "hedef": str(rec["Destination IP"]), "protokol": _int(rec["Protocol"]),
                    "kaynak_port": _int(rec["Source Port"]), "hedef_port": _int(rec["Destination Port"]),
                    "olasilik": round(float(proba[i]), 4), "anahtar": f"{kind[i]}:{key[i]}",
                    "top3": [[n, round(v, 4), round(c, 4)] for n, v, c in top_contributions(sv[row], Xs[row], names)],
                    "etiket_degerlendirme": str(t_te[i]),
                }, ensure_ascii=False) + "\n")

    # karardan kural metnine geçiş süresi: tek akış için SHAP + metin (açıklayıcı önceden kurulu)
    timing_idx = rng.choice(flagged, min(len(flagged), int(rc["latency_rows"])), replace=False) if len(flagged) else []
    times = []
    for i in timing_idx:
        t0 = time.perf_counter()
        xs = pre.transform(X_te.iloc[[i]])
        top = top_contributions(_shap_values(explainer, xs)[0], xs[0], names)
        format_ip_rule(key[i], top, 1, float(proba[i]), model_name, rc["timeout"])
        times.append(time.perf_counter() - t0)

    summary = {
        "model": model_name, "n_features": len(names), "n_flows": int(len(pred)), "n_flagged": int(pred.sum()),
        "flow_attack_recall": float(pred[attack].mean()), "flow_fpr": float(pred[~attack].mean()),
        "reflection_key_share": float((kind[attack] == "yansima").mean()),
        "policy": {k: v for k, v in pol.items()}, "timeout": int(rc["timeout"]), "n_rules": len(activated),
        "attack_blocked_share": float(dropped[attack].mean()), "benign_blocked_share": float(dropped[~attack].mean()),
        "rule_ms_median": float(1000 * np.median(times)) if times else float("nan"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_run_files(cfg, out, splits, len(columns))
    log.info("kural metni: %d kural, saldırı akışlarının %%%.1f'i düşer, normal akışların %%%.2f'si düşer",
             len(activated), 100 * summary["attack_blocked_share"], 100 * summary["benign_blocked_share"])
    return summary


RUNNERS = {"rules": run_rules}
