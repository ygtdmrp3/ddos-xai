"""Uçtan uca: gün sırası kontrolü ve deney çalıştırıcı sentetik veride çalışıyor mu?"""
import json

import pandas as pd
import pytest

from ddosxai import config as C
from ddosxai.data.verify_days import verify_days
from ddosxai.experiment import run_experiment
from ddosxai.models.zoo import MODEL_NAMES


def test_verify_days_detects_reversed_recording_order(pipeline_env):
    cfg = pipeline_env["cfg"]
    out = C.results_dir(cfg) / "data_checks"
    result = verify_days(C.interim_dir(cfg), cfg["days"]["train"], cfg["days"]["test"], out)
    assert result["test_recorded_before_train"] is True
    assert result["split_name_tr"] == "gün (oturum) bazlı bölme"
    assert json.loads((out / "day_order.json").read_text())["days_between"] == 28


def test_baseline_experiment_writes_results(pipeline_env):
    cfg = C.load_config(C.REPO_ROOT / "experiments" / "part2" / "e01_baseline.yaml",
                        overrides=pipeline_env["overrides"])
    metrics = run_experiment(cfg)
    out = C.results_dir(cfg) / cfg["name"]
    for name in ("metrics.csv", "per_type.csv", "config_resolved.yaml", "run_info.json"):
        assert (out / name).exists()
    test_rows = metrics[metrics["split"] == "test"]
    assert set(test_rows["model"]) == {"lr", "rf"}
    assert (test_rows["macro_f1"] > 0.9).all()          # sentetik veri kolay; yalnız akıl sağlığı
    assert test_rows["latency_batch_ms_per_flow"].notna().all()
    assert "portmap_attack_recall" in test_rows.columns
    per_type = pd.read_csv(out / "per_type.csv")
    assert "PortMap" in set(per_type["type"])


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_model_in_the_paper_trains(pipeline_env, model):
    cfg = C.load_config(overrides={**pipeline_env["overrides"],
                                   "name": f"_all_models_{model}", "models": [model]})
    metrics = run_experiment(cfg)
    assert metrics.loc[metrics["split"] == "test", "macro_f1"].iloc[0] > 0.5
