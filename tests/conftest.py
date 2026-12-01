"""Ortak test verisi: sentetik CIC-DDoS2019 paketleri → ingest → prepare (bir kez)."""
from __future__ import annotations

import os

import pytest

# DDOSXAI_DATA yapılandırmadaki veri yolunu ezer; testlerde kalırsa sentetik veri gerçek
# veri klasörüne yazılırdı. Testler her zaman kendi geçici klasörlerini kullanır.
os.environ.pop("DDOSXAI_DATA", None)

from ddosxai import config as C
from ddosxai.data.ingest import find_day_zip, ingest_zip
from ddosxai.data.prepare import prepare
from ddosxai.synth import make_synthetic


def _overrides(root):
    return {
        "paths": {"data_root": str(root / "data"), "results_dir": str(root / "results")},
        "ingest": {"chunksize": 700, "part_rows": 1400},  # dosyalar birden çok parça hâlinde yazılsın
        "sampling": {"max_per_attack": 400},
        "evaluation": {"latency_single_rows": 20},
    }


@pytest.fixture(scope="session")
def pipeline_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("ddosxai")
    cfg = C.load_config(overrides=_overrides(root))
    make_synthetic(C.raw_dir(cfg))
    for day in (cfg["days"]["train"], cfg["days"]["test"]):
        ingest_zip(find_day_zip(C.raw_dir(cfg), day), C.interim_dir(cfg) / day,
                   chunksize=cfg["ingest"]["chunksize"], part_rows=cfg["ingest"]["part_rows"])
    prepare(cfg, C.interim_dir(cfg), C.processed_dir(cfg), C.results_dir(cfg) / "data_checks")
    return {"root": root, "cfg": cfg, "overrides": _overrides(root)}
