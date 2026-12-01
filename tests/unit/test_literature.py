"""G2.8 yardımcıları: literatürdeki seçim yöntemleri, eşik seçimi, örneklem ve yeni modeller."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ddosxai.literature import efs_features, efs_scores, mi_top_features, sample_pool, threshold_for_fpr
from ddosxai.models.zoo import make_pipeline


def _toy(n=1200, seed=0):
    """'a' A türünü, 'b' B türünü ayırır; a_copy a'nın kopyası, const sabit, noise* gürültü."""
    rng = np.random.default_rng(seed)
    t = rng.choice(np.array(["Benign", "A", "B"]), size=n)
    X = pd.DataFrame({
        "a": (t == "A") * 3.0 + rng.normal(size=n),
        "b": (t == "B") * 3.0 + rng.normal(size=n),
        "noise1": rng.normal(size=n),
        "noise2": rng.normal(size=n),
        "const": 1.0,
    })
    X["a_copy"] = 2 * X["a"] + 1
    return X, t


def test_mi_top_features_ranks_informative_columns_first():
    X, t = _toy()
    top = mi_top_features(X, (t != "Benign").astype(int), k=2, sample=1000, seed=0)
    assert len(top) == 2 and set(top) <= {"a", "b", "a_copy"}


def test_golchin_efs_drops_constant_and_correlated_then_intersects_methods():
    X, t = _toy()
    scores = efs_scores(X, t, {"sample": 1200, "correlation_threshold": 0.95, "C": 1.0, "rf_trees": 50}, seed=0)
    assert "const" not in scores["filtered"] and "a_copy" not in scores["filtered"]
    assert set(efs_features(scores, top_n=1)) == {"a", "b"}
    assert set(efs_features(scores, top_n=1)) <= set(efs_features(scores, top_n=3))


def test_threshold_for_fpr_keeps_false_alarms_under_target_without_overshooting():
    benign = np.random.default_rng(1).beta(1, 8, size=5000)
    for target in (0.01, 0.005, 0.001):
        rate = (benign > threshold_for_fpr(benign, target)).mean()
        assert target - 0.002 <= rate <= target


def test_sample_pool_takes_equal_rows_from_listed_classes_only():
    t = np.array(["Benign"] * 50 + ["A"] * 30 + ["B"] * 5 + ["C"] * 40)
    idx = sample_pool(t, classes=["Benign", "A", "B", "Z"], per_class=10, seed=0)
    assert pd.Series(t[idx]).value_counts().to_dict() == {"Benign": 10, "A": 10, "B": 5}
    assert np.array_equal(idx, sample_pool(t, ["Benign", "A", "B", "Z"], 10, seed=0))
    assert len(sample_pool(t, classes=None, per_class=None, seed=0)) == len(t)


LIT_CFG = {"seed": 0, "preprocessing": {"scale_models": ["knn", "svm"], "scaler": "minmax", "resampling": "none"}}


@pytest.mark.parametrize("name", ["knn", "nb", "ds", "j48", "ada", "svm"])
def test_literature_models_fit_and_predict(name):
    X, t = _toy()
    y = (t != "Benign").astype(int)
    pipe = make_pipeline(name, LIT_CFG).fit(X, y)
    assert (pipe.predict(X) == y).mean() > 0.6


def test_minmax_scaler_and_adasyn_are_used_when_configured():
    cfg = {"seed": 0, "preprocessing": {"scale_models": ["knn"], "scaler": "minmax", "resampling": "adasyn"}}
    pipe = make_pipeline("knn", cfg)
    names = [n for n, _ in pipe.steps]
    assert type(pipe.named_steps["scale"]).__name__ == "MinMaxScaler"
    assert names[-2] == "resample"  # örnekleme modelden hemen önce; yalnız fit sırasında çalışır
    X, t = _toy()
    y = (t == "A").astype(int)
    assert pipe.fit(X, y).predict(X).shape == (len(X),)
