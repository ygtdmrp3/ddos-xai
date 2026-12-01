"""G2.8: literatür yöntemlerinin aynı veriyle yeniden üretimi ve çalışma noktası.

Yeniden üretilen çalışmalar (kurulumlar yol haritası 4.5.1'de, ayrıntı deney yaml'larında):
  [9] Aslan 2022: bilgi kazancıyla seçilmiş 20 öznitelik (iki port dahil), Weka'daki altı model;
      küçük örneklemde %70/%30 rastgele bölme ile gün bölmesi, portlu ve portsuz.
  [10] Kayacan 2024: karşılıklı bilgi sırasında ilk 10 öznitelik, min-max, KNN (k = 5), RF, karar
      ağacı, NB; %60/%40 rastgele bölme ile gün bölmesi.
  [6] Golchin 2022: topluluk öznitelik seçimi (sıfır varyans ve 0,95 korelasyon elemesi; her sınıf
      için L1 cezalı LR, L1 cezalı doğrusal SVM ve RF Gini sırası; sınıflar üzerinden birleşim,
      yöntemler üzerinden kesişim), z-skor, RF, LR, SVM, NB, MLP; gün bölmesi.

Bir deney koşullardan oluşur: bölme (`day` ya da eğitim gününde `random`), öznitelikler
(`columns`, `mi_top`, `efs_top` ya da hepsi) ve modele bilerek verilen kimlik sütunları
(`identifiers`). Seçimler yalnız eğitim kısmında yapılır, test kısmı yalnız ölçülür. Sonuçlar
literature.csv'ye yazılır; yarıda kalırsa biten (koşul, model) satırları atlanır.

Çalışma noktası (e11): dağıtılan modelin karar eşiği doğrulama kümesindeki yanlış pozitif
hedeflerine göre seçilir; ADASYN ve dengeli sınıf ağırlığı denenir. Test günü yalnız ölçülür.
"""
from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from .data import schema
from .eval.metrics import binary_metrics, subset_metrics
from .experiment import best_params, load_splits, prepare_data, write_run_files
from .features.basic import build_xy, model_columns
from .features.selection import stratified_sample
from .models.zoo import make_pipeline
from .studies import _out_dir, deployed_model

log = logging.getLogger(__name__)
EFS_METHODS = ("lr_l1", "svm_l1", "rf_gini")
LIT_COLUMNS = ["condition", "split", "model", "repeats", "n_features", "n_train", "n_test",
               "macro_f1", "macro_f1_std", "accuracy", "attack_recall", "fpr", "tnr",
               "portmap_attack_recall", "portmap_attack_f1", "fit_seconds"]
OP_COLUMNS = ["model", "variant", "sampler", "rule", "val_fpr_target", "threshold", "val_fpr",
              "val_attack_recall", "val_macro_f1", "test_fpr", "test_attack_recall", "test_macro_f1",
              "test_portmap_recall", "fit_seconds"]


# ------------------------------------------------------------------ yardımcılar
def _impute(X: pd.DataFrame) -> pd.DataFrame:
    Z = X.replace([np.inf, -np.inf], np.nan)
    return Z.fillna(Z.median()).fillna(0.0)


def _append(path: Path, row: dict, columns: list[str]) -> None:
    pd.DataFrame([row]).reindex(columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False)


def mi_top_features(X: pd.DataFrame, y, k: int, sample: int, seed: int) -> list[str]:
    """[10]: etiketle karşılıklı bilgisi en yüksek k öznitelik (tabakalı örneklemde)."""
    idx = stratified_sample(np.asarray(y), int(sample), seed)
    mi = mutual_info_classif(_impute(X.iloc[idx]).to_numpy(), np.asarray(y)[idx], random_state=seed)
    return [X.columns[j] for j in np.argsort(-mi, kind="stable")[:k]]


def efs_scores(X: pd.DataFrame, y_type, efs: dict, seed: int) -> dict:
    """[6]'nın topluluk seçimi için her yöntemin her sınıftaki öznitelik puanları.

    Önce sıfır varyanslı sütunlar, sonra mutlak korelasyonu eşiği aşan çiftlerin sonraki üyesi
    atılır; kalanlar z-skorlanır. Her sınıf (her saldırı türü ve normal trafik) kalanlara karşı
    ayrılırken L1 cezalı LR ve doğrusal SVM katsayılarının mutlak değeri ile RF Gini önemi alınır.
    """
    t_all = np.asarray(y_type)
    idx = stratified_sample(t_all, int(efs.get("sample", len(X))), seed)
    Z, t = _impute(X.iloc[idx]), t_all[idx]
    varying = [c for c in Z.columns if Z[c].std() > 0]
    corr = np.abs(np.nan_to_num(np.corrcoef(Z[varying].to_numpy(), rowvar=False)))
    threshold = float(efs.get("correlation_threshold", 0.95))
    kept: list[int] = []
    for j in range(len(varying)):
        if all(corr[j, k] <= threshold for k in kept):
            kept.append(j)
    filtered = [varying[j] for j in kept]
    S = StandardScaler().fit_transform(Z[filtered])
    C, trees = float(efs.get("C", 1.0)), int(efs.get("rf_trees", 100))
    scores: dict[str, dict[str, pd.Series]] = {m: {} for m in EFS_METHODS}
    for cls in sorted(set(t)):
        yc = (t == cls).astype(int)
        models = {
            "lr_l1": LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=1000),
            "svm_l1": LinearSVC(penalty="l1", dual=False, C=C, max_iter=5000),
            "rf_gini": RandomForestClassifier(n_estimators=trees, n_jobs=-1, random_state=seed),
        }
        for method, model in models.items():
            model.fit(S, yc)
            values = model.feature_importances_ if method == "rf_gini" else np.abs(model.coef_[0])
            scores[method][cls] = pd.Series(values, index=filtered)
        log.info("EFS: %s sınıfı puanlandı", cls)
    return {"filtered": filtered, "n_input": int(X.shape[1]), "scores": scores}


def efs_features(scores: dict, top_n: int) -> list[str]:
    """Her yöntemde sınıf başına ilk `top_n` (sıfır olmayan) öznitelik; sınıflar üzerinden
    birleşim, yöntemler üzerinden kesişim. top_n büyüdükçe küme yalnız büyür."""
    per_method = []
    for method in EFS_METHODS:
        chosen: set[str] = set()
        for series in scores["scores"][method].values():
            ranked = series[series > 0].sort_values(ascending=False, kind="stable")
            chosen |= set(ranked.index[:top_n])
        per_method.append(chosen)
    final = set.intersection(*per_method)
    return [c for c in scores["filtered"] if c in final]


def threshold_for_fpr(benign_scores, target: float) -> float:
    """'Saldırı' kararı `skor > eşik` iken normal akışlarda yanlış pozitif oranını hedefin
    altında tutan en küçük eşik."""
    return float(np.quantile(np.asarray(benign_scores, dtype=float), 1.0 - float(target), method="higher"))


def sample_pool(t, classes: list[str] | None, per_class: int | None, seed: int) -> np.ndarray:
    """Listelenen sınıflardan (yoksa hepsinden) sınıf başına en çok `per_class` satır (sıralı indeks)."""
    t = np.asarray(t)
    present = set(t)
    rng = np.random.default_rng(seed)
    picks = []
    for cls in (classes or sorted(present)):
        if cls not in present:
            continue
        pos = np.flatnonzero(t == cls)
        if per_class is not None and int(per_class) < len(pos):
            pos = rng.choice(pos, size=int(per_class), replace=False)
        picks.append(pos)
    return np.sort(np.concatenate(picks)) if picks else np.array([], dtype=int)


# ------------------------------------------------------------------ e08–e10: literatür
def _condition_cfg(cfg: dict, cond: dict) -> dict:
    ccfg = copy.deepcopy(cfg)
    ccfg["features"] = {**(ccfg.get("features") or {}), "include_identifiers": list(cond.get("identifiers") or [])}
    return ccfg


def _parts(cond: dict, data: dict, seed: int) -> list:
    """(eğitim, test) çiftleri: gün bölmesinde bir tane, rastgele bölmede her tekrar için bir tane."""
    if cond["split"] == "day":
        return [(data["train"], data["test"])]
    if cond["split"] != "random":
        raise ValueError(f"Bilinmeyen bölme: {cond['split']}")
    X = pd.concat([data["train"][0], data["val"][0]], ignore_index=True)  # yalnız eğitim günü
    y = np.concatenate([data["train"][1], data["val"][1]])
    t = np.concatenate([data["train"][2], data["val"][2]])
    parts = []
    for r in range(int(cond.get("repeats", 1))):
        idx = sample_pool(t, cond.get("classes"), cond.get("per_class"), seed + r)
        tr, te = train_test_split(idx, test_size=float(cond["test_fraction"]), stratify=t[idx],
                                  random_state=seed + r)
        parts.append(((X.iloc[tr], y[tr], t[tr]), (X.iloc[te], y[te], t[te])))
    return parts


def _choose_features(cond: dict, cfg: dict, train: tuple, seed: int, efs_cache: dict, out: Path) -> list[str]:
    X, y, t = train
    if cond.get("mi_top"):
        return mi_top_features(X, y, int(cond["mi_top"]), int(cfg["selection"]["mi_sample"]), seed)
    if cond.get("efs_top"):
        if cond["split"] != "day":
            raise ValueError("EFS yalnız gün bölmesinde tanımlı")
        if "scores" not in efs_cache:
            efs_cache["scores"] = efs_scores(X, t, cfg.get("efs") or {}, seed)
        chosen = efs_features(efs_cache["scores"], int(cond["efs_top"]))
        efs_cache.setdefault("sets", {})[str(cond["efs_top"])] = chosen
        (out / "efs.json").write_text(json.dumps(
            {"n_input": efs_cache["scores"]["n_input"], "filtered": efs_cache["scores"]["filtered"],
             "sets": efs_cache["sets"]}, indent=2, ensure_ascii=False))
        return chosen
    listed = cond.get("columns") or (cfg.get("features") or {}).get("columns")
    if not listed:
        return list(X.columns)
    dropped = set(cfg["columns"]["exclude_from_model"]) - set(cond.get("identifiers") or [])
    chosen = [c for c in listed if c not in dropped]  # modele verilmeyen kimlik sütunları düşer
    missing = [c for c in chosen if c not in X.columns]
    if missing:
        raise KeyError(f"Öznitelikler veride yok: {missing}")
    return chosen


def run_literature(cfg: dict) -> pd.DataFrame:
    out = _out_dir(cfg)
    seed = int(cfg["seed"])
    unseen = cfg["evaluation"]["unseen_type"]
    splits = load_splits(cfg)
    path, feat_path = out / "literature.csv", out / "features.json"
    prev = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["condition", "model"])
    done = set(zip(prev["condition"], prev["model"]))
    features_log = json.loads(feat_path.read_text()) if feat_path.exists() else {}
    efs_cache: dict = {}
    for cond in cfg["conditions"]:
        pending = [m for m in cfg["models"] if (cond["name"], m) not in done]
        if not pending:
            continue
        ccfg = _condition_cfg(cfg, cond)
        columns = model_columns(splits["train"].columns, ccfg)
        data = {k: build_xy(v, ccfg, columns) for k, v in splits.items()}
        parts = _parts(cond, data, seed)
        chosen = [_choose_features(cond, ccfg, train, seed + r, efs_cache, out) for r, (train, _) in enumerate(parts)]
        features_log[cond["name"]] = chosen[0]
        feat_path.write_text(json.dumps(features_log, indent=2, ensure_ascii=False))
        log.info("%s: %d öznitelik, %d parça", cond["name"], len(chosen[0]), len(parts))
        for model_name in pending:
            params = (cfg.get("model_params") or {}).get(model_name) or None
            results, t0 = [], time.perf_counter()
            for ((Xtr, ytr, _), (Xte, yte, tte)), feats in zip(parts, chosen):
                pipe = make_pipeline(model_name, ccfg, params).fit(Xtr[feats], ytr)
                pred = pipe.predict(Xte[feats])
                metrics = binary_metrics(yte, pred)
                metrics.update(subset_metrics(tte, pred, {schema.BENIGN, unseen}, "portmap"))
                results.append(metrics)
            frame = pd.DataFrame(results)
            row = {"condition": cond["name"], "split": cond["split"], "model": model_name, "repeats": len(parts),
                   "n_features": len(chosen[0]), "n_train": len(parts[0][0][1]), "n_test": len(parts[0][1][1]),
                   "macro_f1_std": float(frame["macro_f1"].std(ddof=0)),
                   "fit_seconds": round((time.perf_counter() - t0) / len(parts), 3)}
            for col in ("macro_f1", "accuracy", "attack_recall", "fpr", "portmap_attack_recall", "portmap_attack_f1"):
                row[col] = float(frame[col].mean()) if col in frame else np.nan
            row["tnr"] = 1.0 - row["fpr"]
            _append(path, row, LIT_COLUMNS)
            log.info("%s / %s: makro F1 %.4f, YP %.4f", cond["name"], model_name, row["macro_f1"], row["fpr"])
    write_run_files(cfg, out, splits, len(model_columns(splits["train"].columns, cfg)))
    return pd.read_csv(path)


# ------------------------------------------------------------------ e11: çalışma noktası
def run_operating_point(cfg: dict) -> pd.DataFrame:
    out = _out_dir(cfg)
    splits, data, columns = prepare_data(cfg)
    (X_tr, y_tr, _), (X_va, y_va, _), (X_te, y_te, t_te) = data["train"], data["val"], data["test"]
    model_name, _ = deployed_model(cfg)
    params = {**best_params(cfg).get(model_name, {}), **(cfg.get("model_params") or {}).get(model_name, {})}
    op, unseen = cfg["operating_point"], cfg["evaluation"]["unseen_type"]
    path = out / "operating_point.csv"
    done = set(pd.read_csv(path)["variant"]) if path.exists() else set()
    for variant in op["resampling"]:
        if variant in done:
            continue
        vcfg = copy.deepcopy(cfg)
        vcfg["preprocessing"]["resampling"] = "adasyn" if variant == "adasyn" else "none"
        pipe = make_pipeline(model_name, vcfg, params or None)
        fit_args = {"model__sample_weight": compute_sample_weight("balanced", y_tr)} if variant == "agirlik" else {}
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr, **fit_args)
        seconds = round(time.perf_counter() - t0, 3)
        sampler = getattr(pipe.named_steps.get("resample"), "used_", "")
        s_va, s_te = pipe.predict_proba(X_va)[:, 1], pipe.predict_proba(X_te)[:, 1]
        rules = [("varsayılan", np.nan, None)]
        rules += [(f"doğrulamada YP ≤ {t:g}", float(t), threshold_for_fpr(s_va[y_va == 0], t))
                  for t in op["val_fpr_targets"]]
        for rule, target, thr in rules:
            p_va = pipe.predict(X_va) if thr is None else (s_va > thr).astype(int)
            p_te = pipe.predict(X_te) if thr is None else (s_te > thr).astype(int)
            mv, mt = binary_metrics(y_va, p_va), binary_metrics(y_te, p_te)
            pm = subset_metrics(t_te, p_te, {schema.BENIGN, unseen}, "portmap")
            _append(path, {"model": model_name, "variant": variant, "sampler": sampler, "rule": rule,
                           "val_fpr_target": target, "threshold": 0.5 if thr is None else thr,
                           "val_fpr": mv["fpr"], "val_attack_recall": mv["attack_recall"],
                           "val_macro_f1": mv["macro_f1"], "test_fpr": mt["fpr"],
                           "test_attack_recall": mt["attack_recall"], "test_macro_f1": mt["macro_f1"],
                           "test_portmap_recall": pm.get("portmap_attack_recall", np.nan),
                           "fit_seconds": seconds}, OP_COLUMNS)
        log.info("çalışma noktası %s / %s tamam", model_name, variant)
    write_run_files(cfg, out, splits, len(columns))
    return pd.read_csv(path)


RUNNERS = {"literature": run_literature, "operating_point": run_operating_point}
