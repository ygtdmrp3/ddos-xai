"""İki sonuç klasörünün karşılaştırılması (Docker ve doğal ortam)."""
from __future__ import annotations

import pandas as pd
import pytest

from ddosxai.cli import main
from ddosxai.compare import compare_folders


def _write(root, name, frame):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _two_runs(tmp_path):
    a, b = tmp_path / "docker", tmp_path / "mac"
    _write(a, "e04_models_selected/metrics.csv",
           pd.DataFrame({"model": ["lr", "lr", "rf"], "split": ["val", "test", "test"], "macro_f1": [0.90, 0.80, 0.95]}))
    _write(b, "e04_models_selected/metrics.csv",
           pd.DataFrame({"model": ["lr", "lr"], "split": ["val", "test"], "macro_f1": [0.90, 0.78]}))
    _write(a, "e03_feature_selection/k_curve.csv",
           pd.DataFrame({"k": ["5", "all"], "model": ["rf", "rf"], "test_macro_f1": [0.98, 0.96]}))
    _write(b, "e03_feature_selection/k_curve.csv",
           pd.DataFrame({"k": ["5", "all"], "model": ["rf", "rf"], "test_macro_f1": [0.98, 0.9617]}))
    return a, b


def test_largest_difference_is_reported_per_file_model_and_column(tmp_path):
    out = compare_folders(*_two_runs(tmp_path))
    row = out.query("file == 'e04_models_selected/metrics.csv' and model == 'lr' and column == 'macro_f1'").iloc[0]
    assert row.max_abs_diff == pytest.approx(0.02)
    assert (row.rows_a, row.rows_b, row.rows_matched) == (3, 2, 2)  # rf yalnız bir tarafta


def test_text_keys_such_as_k_all_are_matched_not_compared(tmp_path):
    out = compare_folders(*_two_runs(tmp_path))
    row = out.query("file == 'e03_feature_selection/k_curve.csv' and column == 'test_macro_f1'").iloc[0]
    assert row.max_abs_diff == pytest.approx(0.0017)
    assert set(out.loc[out.file == "e03_feature_selection/k_curve.csv", "column"]) == {"test_macro_f1"}


def test_compare_command_writes_the_table(tmp_path):
    a, b = _two_runs(tmp_path)
    target = tmp_path / "kiyas" / "docker_mac.csv"
    assert main(["compare", str(a), str(b), "--out", str(target)]) == 0
    assert len(pd.read_csv(target)) == len(compare_folders(a, b))
