"""G2.7 çalışmaları: öznitelik seçimi (e03), çok sınıflı ölçüt (e05), LOAO (e06), SHAP (e07).

Her çalışma `results/<ad>/` altına CSV/JSON yazar ve yarıda kalırsa tamamlanan
satırları atlayarak sürer. Seçimlerin hepsi eğitim ve doğrulama kümesiyle yapılır;
test günü yalnız raporlanır.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config as C
from .data import schema
from .eval.metrics import binary_metrics, subset_metrics
from .experiment import best_params, fit_with_grid, prepare_data, write_run_files
from .features.selection import choose_k, rank_features, shap_matrix, stratified_sample, top_features
from .models.zoo import make_pipeline

log = logging.getLogger(__name__)
TREE_MODELS = ("lgbm", "xgb", "rf", "dt")
# Dağıtım adayları: kararı TreeSHAP ile hızlı açıklanabilen modeller. RF dışarıda: e01'de tek akış
# kararı 1 ms hedefini aştı ve derin ormanlarda kesin TreeSHAP çok pahalıdır.
DEPLOY_CANDIDATES = ("lgbm", "xgb", "dt")


def _out_dir(cfg: dict) -> Path:
    out = C.results_dir(cfg) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def _append_row(path: Path, row: dict) -> None:
    frame = pd.DataFrame([row])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


# ------------------------------------------------------------------ e03: öznitelik seçimi
def run_selection(cfg: dict) -> dict:
    """SHAP sırası + k eğrisi; k, referans modelin doğrulama makro F1 kaybına göre seçilir."""
    out = _out_dir(cfg)
    sel = cfg["selection"]
    splits, data, columns = prepare_data({**cfg, "features": {}})
    (X_train, y_train, _), (X_val, y_val, _), (X_test, y_test, t_test) = data["train"], data["val"], data["test"]

    ranking_path = out / "ranking.csv"
    if ranking_path.exists():
        ranking = pd.read_csv(ranking_path)
    else:
        t0 = time.perf_counter()
        ranking = rank_features(X_train, y_train, cfg)
        ranking.to_csv(ranking_path, index=False)
        log.info("sıralama bitti (%.1f sn)", time.perf_counter() - t0)

    sets = {str(k): top_features(ranking, int(k)) for k in sel["k_values"]}
    sets["all"] = list(X_train.columns)
    curve_path = out / "k_curve.csv"
    done = set()
    if curve_path.exists():
        prev = pd.read_csv(curve_path, dtype={"k": str})
        done = set(zip(prev["k"], prev["model"]))
    unseen = cfg["evaluation"]["unseen_type"]
    for key, feats in sets.items():
        for model_name in cfg["models"]:
            if (key, model_name) in done:
                continue
            pipe = make_pipeline(model_name, cfg, (cfg.get("model_params") or {}).get(model_name))
            t0 = time.perf_counter()
            pipe.fit(X_train[feats], y_train)
            seconds = time.perf_counter() - t0
            val = binary_metrics(y_val, pipe.predict(X_val[feats]))
            y_pred = pipe.predict(X_test[feats])
            test = binary_metrics(y_test, y_pred)
            pm = subset_metrics(t_test, y_pred, {unseen, schema.BENIGN}, prefix="unseen")
            _append_row(curve_path, {
                "k": key, "model": model_name, "n_features": len(feats),
                "val_macro_f1": val["macro_f1"], "val_fpr": val["fpr"],
                "test_macro_f1": test["macro_f1"], "test_fpr": test["fpr"],
                "test_attack_recall": test["attack_recall"],
                "unseen_attack_recall": pm.get("unseen_attack_recall", np.nan),
                "fit_seconds": round(seconds, 3),
            })
            log.info("k=%s %s: doğrulama %.4f, test %.4f", key, model_name, val["macro_f1"], test["macro_f1"])

    curve = pd.read_csv(curve_path, dtype={"k": str})
    pick = choose_k(curve, sel["reference_model"], list(sel["candidate_k"]), float(sel["max_f1_loss"]))
    result = {
        **pick,
        "features": sets[str(pick["k"])],
        "reference_model": sel["reference_model"],
        "rule": (f"{sel['candidate_k']} içinden, {sel['reference_model']} doğrulama makro F1 kaybı "
                 f"tüm özniteliklere göre {sel['max_f1_loss']} ve altında olan en küçük k"),
    }
    (out / "selected_features.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_run_files(cfg, out, splits, len(columns))
    return result


# ------------------------------------------------------------------ e05: çok sınıflı ölçüt
def run_multiclass(cfg: dict) -> pd.DataFrame:
    """İkincil ölçüt (K7): iki günde ortak saldırı türlerinde çok sınıflı makro F1 (test günü)."""
    out = _out_dir(cfg)
    splits, data, columns = prepare_data(cfg)
    (X_train, _, t_train), (X_val, _, t_val), (X_test, _, t_test) = data["train"], data["val"], data["test"]
    common = [t for t in cfg["evaluation"]["common_types"] if t in set(t_train) and t in set(t_test)]
    inherited = best_params(cfg)
    path = out / "multiclass.csv"
    done = set(pd.read_csv(path)["model"]) if path.exists() else set()
    for model_name in cfg["models"]:
        if model_name in done:
            continue
        labels = np.unique(t_train)
        to_int = {lab: i for i, lab in enumerate(labels)}
        params = {**inherited.get(model_name, {}), **(cfg.get("model_params") or {}).get(model_name, {})}
        if model_name == "xgb":
            params["eval_metric"] = "mlogloss"
        pipe = make_pipeline(model_name, cfg, params or None)
        t0 = time.perf_counter()
        pipe.fit(X_train, np.vectorize(to_int.get)(t_train))
        seconds = time.perf_counter() - t0
        row = {"model": model_name, "common_types": " ".join(common), "fit_seconds": round(seconds, 3)}
        for split, X, t in (("val", X_val, t_val), ("test", X_test, t_test)):
            pred = labels[pipe.predict(X)]
            row[f"{split}_macro_f1_common"] = float(f1_score(t, pred, labels=common, average="macro", zero_division=0))
            row[f"{split}_macro_f1_all_seen"] = float(
                f1_score(t, pred, labels=[x for x in labels if x in set(t)], average="macro", zero_division=0))
            if split == "test":
                for typ, f in zip(common, f1_score(t, pred, labels=common, average=None, zero_division=0)):
                    row[f"test_f1_{typ}"] = float(f)
                cm = pd.crosstab(pd.Series(t, name="gerçek"), pd.Series(pred, name="tahmin"))
                cm.to_csv(out / f"confusion_test_{model_name}.csv")
        _append_row(path, row)
        log.info("%s çok sınıflı: test ortak türler makro F1 %.4f", model_name, row["test_macro_f1_common"])
    write_run_files(cfg, out, splits, len(columns))
    return pd.read_csv(path)


# ------------------------------------------------------------------ e06: LOAO
def run_loao(cfg: dict) -> pd.DataFrame:
    """Her saldırı türü eğitimden çıkarılır; o türün akışlarını yakalama oranı ölçülür."""
    out = _out_dir(cfg)
    splits, data, columns = prepare_data(cfg)
    (X_train, y_train, t_train), (X_val, y_val, t_val) = data["train"], data["val"]
    pool_X = pd.concat([X_train, X_val], ignore_index=True)
    pool_t = np.concatenate([t_train, t_val])
    inherited = best_params(cfg)
    attack_types = sorted(set(t_train) - {schema.BENIGN})
    path = out / "loao.csv"
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev["held_out"], prev["model"]))
    for held in attack_types:
        keep = t_train != held
        for model_name in cfg["models"]:
            if (held, model_name) in done:
                continue
            pipe = make_pipeline(model_name, cfg, {**inherited.get(model_name, {}),
                                                   **(cfg.get("model_params") or {}).get(model_name, {})} or None)
            pipe.fit(X_train[keep], y_train[keep])
            held_mask = pool_t == held
            recall = float(pipe.predict(pool_X[held_mask]).mean())
            val_keep = t_val != held
            val = binary_metrics(y_val[val_keep], pipe.predict(X_val[val_keep]))
            _append_row(path, {"held_out": held, "model": model_name, "n_held": int(held_mask.sum()),
                               "held_out_recall": recall, "val_macro_f1_others": val["macro_f1"],
                               "val_fpr": val["fpr"]})
            log.info("LOAO %s / %s: yakalama %.4f", held, model_name, recall)
    write_run_files(cfg, out, splits, len(columns))
    return pd.read_csv(path)


# ------------------------------------------------------------------ e07: SHAP
def deployed_model(cfg: dict) -> tuple[str, dict]:
    """Dağıtılacak modeli yalnız eğitim gününün verisiyle seçer.

    1. Adaylar (lgbm, xgb, dt) içinde doğrulama makro F1'i en iyiye `tolerans` kadar yakın olanlar.
    2. Bunlardan görülmemiş saldırı testinde (LOAO) ortalama yakalama oranı en yüksek olan.
    3. Eşitlikte aday sırası. Test günü bu seçimde kullanılmaz.
    """
    sh = cfg.get("shap") or {}
    if sh.get("model"):
        return sh["model"], {"rule": "elle seçildi"}
    metrics = pd.read_csv(C.results_dir(cfg) / sh["choose_from"])
    val = metrics[(metrics["split"] == "val") & metrics["model"].isin(DEPLOY_CANDIDATES)][["model", "macro_f1"]]
    if val.empty:
        raise ValueError(f"{sh['choose_from']} içinde aday model ({', '.join(DEPLOY_CANDIDATES)}) yok")
    tol = float(sh.get("val_tolerance", cfg["selection"]["max_f1_loss"]))
    best = float(val["macro_f1"].max())
    tied = val[val["macro_f1"] >= best - tol].copy()
    tied["order"] = tied["model"].map({m: i for i, m in enumerate(DEPLOY_CANDIDATES)})
    tied["loao_mean_recall"] = np.nan
    loao_path = C.results_dir(cfg) / sh["loao_from"] if sh.get("loao_from") else None
    if loao_path is not None and loao_path.exists():
        loao = pd.read_csv(loao_path).groupby("model")["held_out_recall"].mean()
        tied["loao_mean_recall"] = tied["model"].map(loao)
    tied = tied.sort_values(["loao_mean_recall", "order"], ascending=[False, True], na_position="last")
    info = {
        "rule": (f"doğrulama makro F1'i en iyiden en çok {tol} düşük adaylar içinde LOAO ortalama "
                 "yakalama oranı en yüksek olan; eşitlikte lgbm, xgb, dt sırası"),
        "candidates": tied.drop(columns="order").round(6).to_dict(orient="records"),
    }
    return str(tied.iloc[0]["model"]), info


def run_shap(cfg: dict) -> dict:
    """Seçilen modelin test günündeki genel ve tür başına SHAP özetleri, iki şekil."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    out = _out_dir(cfg)
    splits, data, columns = prepare_data(cfg)
    (X_train, y_train, _), (X_test, _, t_test) = data["train"], data["test"]
    model_name, choice = deployed_model(cfg)
    params = best_params(cfg).get(model_name, {})
    pipe = make_pipeline(model_name, cfg, params or None).fit(X_train, y_train)
    n = int((cfg.get("shap") or {}).get("sample", 3000))
    idx = stratified_sample(t_test, n, int(cfg["seed"]) + 7)
    Xs = pipe[:-1].transform(X_test.iloc[idx])
    names = list(pipe[:-1].get_feature_names_out(list(X_train.columns)))
    values = shap_matrix(pipe[-1], Xs)

    glob = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    glob = glob.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    glob.to_csv(out / "shap_global.csv", index=False)

    types = t_test[idx]
    rows = []
    for typ in sorted(set(types)):
        mask = types == typ
        mean_abs = np.abs(values[mask]).mean(axis=0)
        mean_signed = values[mask].mean(axis=0)
        top = np.argsort(-mean_abs)[:3]
        rows.append({"type": typ, "n": int(mask.sum()),
                     **{f"top{i + 1}": names[j] for i, j in enumerate(top)},
                     **{f"top{i + 1}_shap": float(mean_signed[j]) for i, j in enumerate(top)}})
    pd.DataFrame(rows).to_csv(out / "shap_per_type.csv", index=False)

    top_n = min(15, len(names))
    plt.figure(figsize=(6, 4.5))
    shown = glob.head(top_n).iloc[::-1]
    plt.barh(shown["feature"], shown["mean_abs_shap"], color="#4a6fa5")
    plt.xlabel("Ortalama |SHAP| (log-odds)")
    plt.tight_layout()
    plt.savefig(out / "shap_bar.png", dpi=200)
    plt.close()
    shap.summary_plot(values, Xs, feature_names=names, max_display=top_n, show=False, plot_size=(7, 5))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP değeri (log-odds; artı yön saldırı)")
    if len(fig.axes) > 1:  # renk çubuğu
        fig.axes[-1].set_ylabel("Öznitelik değeri")
        fig.axes[-1].set_yticklabels(["Düşük", "Yüksek"])
    plt.tight_layout()
    plt.savefig(out / "shap_beeswarm.png", dpi=200)
    plt.close("all")

    result = {"model": model_name, "params": params, "choice": choice, "sample": int(len(idx)),
              "top3_global": glob["feature"].head(3).tolist()}
    (out / "shap_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_run_files(cfg, out, splits, len(columns))
    return result


RUNNERS = {"feature_selection": run_selection, "multiclass": run_multiclass, "loao": run_loao, "shap": run_shap}
