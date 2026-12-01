"""Süre sınırıyla parça parça çalışma: sonuç tek seferde çalıştırmayla aynı olmalı."""
import io
import json
import shutil
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from ddosxai import config as C
from ddosxai.cli import INCOMPLETE, main
from ddosxai.data.ingest import SkipLines, find_day_zip, ingest_zip
from ddosxai.data.prepare import prepare
from ddosxai.experiment import run_experiment

PAST = -1.0  # deadline = şimdi - 1 sn: her çağrı yalnız zorunlu en küçük adımı atar


def _day_frame(folder):
    files = sorted(folder.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _manifest_view(manifest):
    return [{k: f[k] for k in ("file", "rows", "labels", "labels_raw", "rows_with_nan_or_inf", "ts_min", "ts_max")}
            for f in manifest["files"]]


@pytest.mark.parametrize("n_skip", [0, 1, 7, 999, 1000, 1500])
def test_skiplines_matches_plain_slicing(n_skip):
    header = b"a,b,c\r\n"
    lines = [f"{i},{i * 2},x{i}\r\n".encode() for i in range(1000)]
    raw = io.BytesIO(header + b"".join(lines))
    got = io.BufferedReader(SkipLines(raw, n_skip, block=64)).read()  # küçük blok: sınırlar sınansın
    assert got == header + b"".join(lines[n_skip:])


@pytest.mark.parametrize("workers", [1, 2])
def test_ingest_resumed_in_slices_equals_one_shot(pipeline_env, tmp_path, workers):
    cfg = pipeline_env["cfg"]
    for day in (cfg["days"]["train"], cfg["days"]["test"]):
        zip_path, out = find_day_zip(C.raw_dir(cfg), day), tmp_path / day
        calls, result = 0, None
        while result is None:
            calls += 1
            assert calls < 60
            result = ingest_zip(zip_path, out, chunksize=cfg["ingest"]["chunksize"],
                                part_rows=cfg["ingest"]["part_rows"], deadline=time.monotonic() + PAST,
                                workers=workers)
        assert calls > 2  # gerçekten parça parça ilerledi
        reference = C.interim_dir(cfg) / day
        pd.testing.assert_frame_equal(_day_frame(out), _day_frame(reference))
        ref_manifest = yaml.safe_load((reference / "manifest.json").read_text())
        assert _manifest_view(result) == _manifest_view(ref_manifest)


def test_ingest_resumes_after_part_size_change(pipeline_env, tmp_path):
    """Parça boyu iki çalışma arasında değişse bile satır kaybı ya da tekrarı olmaz."""
    cfg = pipeline_env["cfg"]
    day = cfg["days"]["train"]
    zip_path, out = find_day_zip(C.raw_dir(cfg), day), tmp_path / day
    assert ingest_zip(zip_path, out, chunksize=700, part_rows=1400, deadline=time.monotonic() + PAST) is None
    while ingest_zip(zip_path, out, chunksize=350, part_rows=350, deadline=None) is None:
        pass
    pd.testing.assert_frame_equal(_day_frame(out), _day_frame(C.interim_dir(cfg) / day))


@pytest.mark.parametrize("workers", [1, 2])
def test_prepare_resumed_in_slices_equals_one_shot(pipeline_env, tmp_path, workers):
    cfg = pipeline_env["cfg"]
    out, checks = tmp_path / C.processed_dir(cfg).name, tmp_path / "checks"
    calls, summary = 0, None
    while summary is None:
        calls += 1
        assert calls < 60
        summary = prepare(cfg, C.interim_dir(cfg), out, checks, deadline=time.monotonic() + PAST, workers=workers)
    assert calls > 2
    reference = C.processed_dir(cfg)
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(pd.read_parquet(out / f"{name}.parquet"),
                                      pd.read_parquet(reference / f"{name}.parquet"))


def test_cli_returns_incomplete_until_done(pipeline_env, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(C.raw_dir(pipeline_env["cfg"]), root / "raw")
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "base": str(C.DEFAULT_CONFIG),
        "paths": {"data_root": str(root), "results_dir": str(tmp_path / "results")},
        "ingest": {"chunksize": 700, "part_rows": 1400},
        "sampling": {"max_per_attack": 400},
    }))
    for command in ("ingest", "prepare"):
        codes = []
        while not codes or codes[-1] == INCOMPLETE:
            codes.append(main([command, "--config", str(cfg_file), "--max-seconds", "1e-9"]))
            assert len(codes) < 60
        assert codes[-1] == 0 and INCOMPLETE in codes
    cfg = C.load_config(cfg_file)
    for name in ("train", "val", "test"):
        assert (C.processed_dir(cfg) / f"{name}.parquet").exists()


def test_run_models_merges_with_existing_results(pipeline_env):
    base = {**pipeline_env["overrides"], "name": "_merge_check"}
    run_experiment(C.load_config(overrides={**base, "models": ["lr", "dt"]}))
    first = pd.read_csv(C.results_dir(pipeline_env["cfg"]) / "_merge_check" / "metrics.csv")
    run_experiment(C.load_config(overrides={**base, "models": ["dt"]}), merge=True)
    out = C.results_dir(pipeline_env["cfg"]) / "_merge_check"
    merged = pd.read_csv(out / "metrics.csv")
    assert sorted(merged["model"].unique()) == ["dt", "lr"]
    assert len(merged) == len(first)
    per_type = pd.read_csv(out / "per_type.csv")
    assert sorted(per_type["model"].unique()) == ["dt", "lr"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["experiment"] == "_merge_check"
    assert info["versions"]["cpu_count"] >= 1 and "cpu" in info["versions"]
    assert yaml.safe_load((out / "config_resolved.yaml").read_text())["models"] == ["lr", "dt"]
    lr_before = first[first["model"] == "lr"].reset_index(drop=True)
    lr_after = merged[merged["model"] == "lr"].reset_index(drop=True)
    assert np.allclose(lr_before["macro_f1"], lr_after["macro_f1"])
