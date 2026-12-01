"""Temizlik ve örnekleme kuralları (K4, K5)."""
import numpy as np
import pandas as pd

from ddosxai import config as C
from ddosxai.data import schema
from ddosxai.data.prepare import BottomK, DistinctCounter, _mix, sample_day


def _cleaning(env, day):
    tag = C.processed_dir(env["cfg"]).name
    return pd.read_csv(C.results_dir(env["cfg"]) / "data_checks" / f"cleaning_{tag}_{day}.csv").set_index("class")


def _splits(env):
    folder = C.processed_dir(env["cfg"])
    return {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("train", "val", "test")}


def test_no_duplicate_rows_in_any_split(pipeline_env):
    cfg = pipeline_env["cfg"]
    for frame in _splits(pipeline_env).values():
        key = schema.feature_candidates(frame.columns, cfg["columns"]["exclude_from_model"]) + [schema.LABEL]
        assert not frame.duplicated(subset=key).any()


def test_cap_per_attack_and_all_benign_kept(pipeline_env):
    cap = pipeline_env["cfg"]["sampling"]["max_per_attack"]
    report = _cleaning(pipeline_env, "01-12")
    attacks = report.drop(index=schema.BENIGN)
    assert (attacks["sampled"] <= cap).all()
    assert (attacks["sampled"] == np.minimum(attacks["rows_unique_kept"], cap)).all()
    assert report.loc[schema.BENIGN, "sampled"] == report.loc[schema.BENIGN, "rows_unique_kept"]


def test_duplicates_are_counted(pipeline_env):
    report = _cleaning(pipeline_env, "01-12")
    assert (report["rows_unique"] < report["rows_total"]).all()


def test_nonfinite_policy_follows_threshold(pipeline_env):
    report = _cleaning(pipeline_env, "01-12")
    # Sentetik veride DNS satırlarının ~%5'i bozuk (→ doldur), SYN'in ~%0,4'ü (→ at).
    assert report.loc["DNS", "nonfinite_policy"] == "impute"
    assert report.loc["SYN", "nonfinite_policy"] == "drop"
    splits = _splits(pipeline_env)
    train = pd.concat([splits["train"], splits["val"]])
    flow_bytes = train["Flow Bytes/s"].to_numpy()
    labels = train[schema.LABEL].to_numpy()
    assert (~np.isfinite(flow_bytes[labels == "DNS"])).any()
    assert np.isfinite(flow_bytes[labels == "SYN"]).all()


def test_sampling_is_reproducible_and_seed_dependent(pipeline_env):
    cfg = pipeline_env["cfg"]
    day_dir = C.interim_dir(cfg) / cfg["days"]["train"]
    a, _ = sample_day(day_dir, cfg)
    b, _ = sample_day(day_dir, cfg)
    c, _ = sample_day(day_dir, {**cfg, "seed": cfg["seed"] + 1})
    key = ["Flow Duration", "Fwd Packet Length Mean", schema.LABEL]
    sig = lambda f: set(map(tuple, f[key].astype(str).to_numpy()))
    assert sig(a) == sig(b)
    assert sig(a) != sig(c)


def test_bottomk_keeps_smallest_distinct_keys():
    pool = BottomK(3)
    pool.offer(np.array([9, 4, 4, 7], dtype=np.uint64), pd.DataFrame({"v": [9, 4, 4, 7]}))
    pool.offer(np.array([1, 8], dtype=np.uint64), pd.DataFrame({"v": [1, 8]}))
    assert pool.keys.tolist() == [1, 4, 7]
    assert sorted(pool.rows["v"].tolist()) == [1, 4, 7]


def test_distinct_counter_and_mix_are_consistent():
    keys = np.array([5, 5, 6, 7, 7, 7], dtype=np.uint64)
    counter = DistinctCounter(compact_every=2)
    for k in keys:
        counter.add(np.array([k], dtype=np.uint64))
    assert counter.count == 3
    assert len(np.unique(_mix(keys, 1))) == 3  # karıştırma birebir


def test_processed_folder_changes_when_sampling_inputs_change(pipeline_env):
    # Ör. Inbound'u modele geri almak tekrar anahtarını değiştirir → eski örneklem kullanılmamalı.
    cfg = pipeline_env["cfg"]
    without_inbound = [c for c in cfg["columns"]["exclude_from_model"] if c != "Inbound"]
    other = {**cfg, "columns": {**cfg["columns"], "exclude_from_model": without_inbound}}
    assert C.processed_dir(cfg) != C.processed_dir(other)
    assert C.processed_dir(cfg) == C.processed_dir(dict(cfg))


def test_scan_cache_is_shared_across_split_settings(pipeline_env):
    cfg = pipeline_env["cfg"]
    same = [C.load_config(overrides={**pipeline_env["overrides"], **o}) for o in (
        {}, {"validation": {"by": "time"}}, {"cleaning": {"impute_if_class_loss_above": 0.5}},
        {"days": {"train": "03-11", "test": "01-12"}})]
    assert len({C.scan_cache_dir(c) for c in same}) == 1
    assert len({C.processed_dir(c) for c in same}) == len(same)
    other = C.load_config(overrides={**pipeline_env["overrides"], "seed": cfg["seed"] + 1})
    assert C.scan_cache_dir(other) != C.scan_cache_dir(cfg)
