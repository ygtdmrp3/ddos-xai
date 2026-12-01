"""Sızıntı testleri (yol haritası 4.3): günler ayrık, doğrulama zaman sonundan,
kimlik sütunları modelde yok, dönüştürücüler yalnız eğitimde fit ediliyor."""
import numpy as np
import pandas as pd

from ddosxai import config as C
from ddosxai.data import schema
from ddosxai.features.basic import build_xy, model_columns
from ddosxai.models.zoo import make_pipeline


def _splits(env):
    folder = C.processed_dir(env["cfg"])
    return {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("train", "val", "test")}


def test_train_and_test_come_from_different_days(pipeline_env):
    cfg, s = pipeline_env["cfg"], _splits(pipeline_env)
    assert set(s["train"][schema.DAY]) == {cfg["days"]["train"]}
    assert set(s["val"][schema.DAY]) == {cfg["days"]["train"]}
    assert set(s["test"][schema.DAY]) == {cfg["days"]["test"]}
    train_dates = set(s["train"][schema.TIMESTAMP].dt.date)
    test_dates = set(s["test"][schema.TIMESTAMP].dt.date)
    assert train_dates.isdisjoint(test_dates)


def test_validation_is_time_tail_of_each_class(pipeline_env):
    s = _splits(pipeline_env)
    for cls, val_part in s["val"].groupby(schema.LABEL):
        train_part = s["train"].loc[s["train"][schema.LABEL] == cls]
        assert val_part[schema.TIMESTAMP].min() >= train_part[schema.TIMESTAMP].max()


def test_validation_takes_the_last_fifth_of_every_class(pipeline_env):
    import math
    s = _splits(pipeline_env)
    assert pipeline_env["cfg"]["validation"]["by"] == "rows"
    both = pd.concat([s["train"], s["val"]])
    for cls, part in both.groupby(schema.LABEL):
        n = int(part[schema.TIMESTAMP].notna().sum())
        n_val = int((s["val"][schema.LABEL] == cls).sum())
        assert n_val == n - math.ceil(0.8 * n)


def test_identity_columns_never_reach_the_model(pipeline_env):
    cfg, s = pipeline_env["cfg"], _splits(pipeline_env)
    cols = model_columns(s["train"].columns, cfg)
    forbidden = set(cfg["columns"]["exclude_from_model"]) | {
        "Flow ID", "Unnamed: 0", "SimillarHTTP", schema.LABEL, schema.LABEL_RAW, schema.SOURCE_FILE, schema.DAY}
    assert forbidden.isdisjoint(cols)
    assert "Inbound" not in cols  # K13


def test_transformers_are_fit_on_training_data_only(pipeline_env):
    cfg, s = pipeline_env["cfg"], _splits(pipeline_env)
    cols = model_columns(s["train"].columns, cfg)
    X_tr, y_tr, _ = build_xy(s["train"], cfg, cols)
    X_te, _, _ = build_xy(s["test"], cfg, cols)

    pipe = make_pipeline("lr", cfg).fit(X_tr, y_tr)
    pre = pipe[:-2]  # NaN/Inf → medyan → sabit/kopya eleme (ölçekleyiciden önceki adımlar)
    train_features = pre.transform(X_tr)
    assert np.allclose(pipe.named_steps["scale"].mean_, train_features.mean(axis=0))

    # Test verisini bozmak öğrenilen hiçbir parametreyi değiştirmemeli.
    X_te_shifted = X_te * 1000 + 7
    pipe.predict(X_te_shifted)
    assert np.allclose(pipe.named_steps["scale"].mean_, train_features.mean(axis=0))
    medians = pipe.named_steps["impute"].statistics_
    finite_train = np.where(np.isfinite(X_tr.to_numpy()), X_tr.to_numpy(), np.nan)
    assert np.allclose(medians, np.nan_to_num(np.nanmedian(finite_train, axis=0)), equal_nan=True)


def test_duplicate_and_constant_columns_are_dropped(pipeline_env):
    cfg, s = pipeline_env["cfg"], _splits(pipeline_env)
    cols = model_columns(s["train"].columns, cfg)
    X_tr, y_tr, _ = build_xy(s["train"], cfg, cols)
    pipe = make_pipeline("rf", cfg).fit(X_tr, y_tr)
    kept = set(pipe[:-1].get_feature_names_out(list(X_tr.columns)))
    assert "Fwd Header Length" in kept and "Fwd Header Length.1" not in kept
    assert "Bwd PSH Flags" not in kept


def test_identifiers_enter_only_when_an_ablation_asks(pipeline_env):
    cfg, s = pipeline_env["cfg"], _splits(pipeline_env)
    ids = ["Source IP", "Destination IP", "Source Port", "Destination Port", "Timestamp", "Inbound"]
    abl = {**cfg, "features": {"include_identifiers": ids}}
    cols = model_columns(s["train"].columns, abl)
    assert set(ids) <= set(cols)
    X, _, _ = build_xy(s["train"], abl, cols)
    assert np.isfinite(X[ids].to_numpy()).all()
    ip = s["train"]["Source IP"].iloc[0]
    expected = float(int(__import__("ipaddress").ip_address(ip)))
    assert X["Source IP"].iloc[0] == expected
    assert X["Timestamp"].iloc[0] == (s["train"]["Timestamp"].iloc[0] - pd.Timestamp("1970-01-01")).total_seconds()
