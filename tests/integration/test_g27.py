"""G2.7 zinciri sentetik veride: seçim (e03) → modeller (e04) → çok sınıflı (e05) → LOAO (e06) → SHAP (e07)."""
import json

import numpy as np
import pandas as pd

from ddosxai import config as C
from ddosxai.experiment import run_experiment
from ddosxai.features.selection import choose_k, rank_features, stratified_sample
from ddosxai.studies import DEPLOY_CANDIDATES, run_loao, run_multiclass, run_selection, run_shap

FAST = {"selection": {"mi_sample": 1500, "mi_keep": 12, "shap_sample": 400,
                      "k_values": [3, 5], "candidate_k": [3, 5]}}


def _cfg(env, file_name, models):
    return C.load_config(C.REPO_ROOT / "experiments" / "part2" / file_name,
                         overrides={**env["overrides"], **FAST, "models": models})


def test_stratified_sample_keeps_class_shares():
    y = np.array([0] * 900 + [1] * 100)
    idx = stratified_sample(y, 200, seed=1)
    assert len(idx) == 200 and abs(y[idx].mean() - 0.1) < 0.01
    assert np.array_equal(idx, stratified_sample(y, 200, seed=1))


def test_rank_features_drops_constant_duplicate_and_correlated(pipeline_env):
    rng = np.random.default_rng(0)
    n = 3000
    x1 = rng.normal(size=n)
    y = (x1 + 0.3 * rng.normal(size=n) > 0).astype(int)
    X = pd.DataFrame({"x1": x1, "x1_copy": x1, "x1_scaled": 2 * x1 + 1 + 1e-3 * rng.normal(size=n),
                      "const": 1.0, "noise": rng.normal(size=n)})
    cfg = {**pipeline_env["cfg"], "selection": {**pipeline_env["cfg"]["selection"], "mi_sample": n,
                                                "mi_keep": 10, "shap_sample": 500}}
    table = rank_features(X, y, cfg).set_index("feature")
    assert table.loc["x1_copy", "status"] == "sabit ya da kopya"
    assert table.loc["const", "status"] == "sabit ya da kopya"
    pair = table.loc[["x1", "x1_scaled"], "status"].tolist()
    assert sorted(s == "aday" for s in pair) == [False, True]          # ikisinden biri kalır
    kept = "x1" if table.loc["x1", "status"] == "aday" else "x1_scaled"
    assert table.loc[kept, "shap_rank"] == 1
    assert table.loc[kept, "top5_freq"] == 1.0                     # her turda ilk sırada
    assert abs(table["shap_mean_abs"].sum() - 1) < 1e-9            # turlar ölçeklenip ortalandı


def test_choose_k_takes_smallest_k_within_loss():
    curve = pd.DataFrame({"k": ["5", "10", "15", "all"], "model": "lgbm",
                          "val_macro_f1": [0.990, 0.996, 0.999, 0.999]})
    assert choose_k(curve, "lgbm", [5, 10, 15], 0.005)["k"] == 10
    strict = choose_k(curve, "lgbm", [5, 10], 0.0001)
    assert strict["k"] == 10 and strict["rule_met"] is False


def test_g27_chain_on_synthetic_data(pipeline_env):
    out = C.results_dir(pipeline_env["cfg"])

    sel = run_selection(_cfg(pipeline_env, "e03_feature_selection.yaml", ["lr", "dt", "lgbm"]))
    assert sel["k"] in (3, 5) and len(sel["features"]) == sel["k"]
    curve = pd.read_csv(out / "e03_feature_selection" / "k_curve.csv", dtype={"k": str})
    assert len(curve) == 3 * 3 and set(curve["k"]) == {"3", "5", "all"}
    run_selection(_cfg(pipeline_env, "e03_feature_selection.yaml", ["lr", "dt", "lgbm"]))  # kaldığı yerden
    assert len(pd.read_csv(out / "e03_feature_selection" / "k_curve.csv")) == 9

    metrics = run_experiment(_cfg(pipeline_env, "e04_models_selected.yaml", ["lr", "dt", "lgbm"]))
    assert (metrics["n_features_in"] == sel["k"]).all()
    assert (metrics["grid_size"] == 3).all() and metrics["params"].notna().all()
    params = json.loads((out / "e04_models_selected" / "best_params.json").read_text())
    assert set(params) == {"lr", "dt", "lgbm"}

    mc = run_multiclass(_cfg(pipeline_env, "e05_multiclass.yaml", ["lr", "lgbm"]))
    assert set(mc["model"]) == {"lr", "lgbm"} and mc["test_macro_f1_common"].between(0, 1).all()

    loao = run_loao(_cfg(pipeline_env, "e06_loao.yaml", ["lr", "dt"]))
    train_types = set(pd.read_parquet(C.processed_dir(pipeline_env["cfg"]) / "train.parquet")["Label"]) - {"Benign"}
    assert set(loao["held_out"]) == train_types and len(loao) == 2 * len(train_types)
    assert loao["held_out_recall"].between(0, 1).all()

    shap_out = run_shap(_cfg(pipeline_env, "e07_shap.yaml", []))
    assert shap_out["model"] in DEPLOY_CANDIDATES and len(shap_out["top3_global"]) == 3
    for name in ("shap_global.csv", "shap_per_type.csv", "shap_bar.png", "shap_beeswarm.png"):
        assert (out / "e07_shap" / name).exists()

    # Diğer model türlerinin çok sınıflı eğitimi ve SHAP'ı da çalışmalı
    mc2 = run_multiclass(_cfg(pipeline_env, "e05_multiclass.yaml", ["xgb", "mlp", "dt", "rf"]))
    assert {"xgb", "mlp", "dt", "rf"} <= set(mc2["model"])
    for forced in ("xgb", "dt"):
        cfg = _cfg(pipeline_env, "e07_shap.yaml", [])
        cfg["shap"] = {**cfg["shap"], "model": forced, "sample": 300}
        assert run_shap(cfg)["model"] == forced


def test_deployed_model_uses_loao_among_near_ties(tmp_path):
    from ddosxai.studies import deployed_model

    res = tmp_path / "results"
    (res / "m").mkdir(parents=True)
    pd.DataFrame({"model": ["dt", "lgbm", "xgb", "lr"], "split": "val",
                  "macro_f1": [0.9978, 0.9970, 0.9900, 0.9990]}).to_csv(res / "m" / "metrics.csv", index=False)
    pd.DataFrame({"model": ["dt", "dt", "lgbm", "lgbm", "xgb", "xgb"], "held_out": ["A", "B"] * 3,
                  "held_out_recall": [0.90, 0.98, 0.95, 0.99, 1.0, 1.0]}).to_csv(res / "m" / "loao.csv", index=False)
    cfg = {"paths": {"results_dir": str(res)}, "selection": {"max_f1_loss": 0.005},
           "shap": {"choose_from": "m/metrics.csv", "loao_from": "m/loao.csv"}}
    model, info = deployed_model(cfg)
    assert model == "lgbm"                                   # xgb doğrulamada 0,5 puandan fazla geride
    assert {c["model"] for c in info["candidates"]} == {"dt", "lgbm"}
    cfg["shap"].pop("loao_from")
    assert deployed_model(cfg)[0] == "lgbm"                  # LOAO yoksa aday sırası
