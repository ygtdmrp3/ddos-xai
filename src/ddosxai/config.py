"""Yapılandırma yükleme.

Deney dosyaları `base:` ile ortak yapılandırmayı devralır; deney dosyasındaki
anahtarlar ortak değerlerin üzerine yazılır. Yollar burada tek yerden çözülür.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """YAML dosyasını (ve varsa `base` zincirini) okuyup tek sözlük döndürür."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base_ref = cfg.pop("base", None)
    if base_ref:
        base_path = (path.parent / base_ref).resolve()
        cfg = _deep_merge(load_config(base_path), cfg)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    cfg.setdefault("_source", str(path))
    return cfg


def data_root(cfg: dict) -> Path:
    env = os.environ.get("DDOSXAI_DATA")
    root = Path(env).expanduser() if env else Path(cfg["paths"]["data_root"]).expanduser()
    return root if root.is_absolute() else (REPO_ROOT / root)


def raw_dir(cfg: dict) -> Path:
    return data_root(cfg) / cfg["paths"]["raw_subdir"]


def interim_dir(cfg: dict) -> Path:
    return data_root(cfg) / cfg["paths"]["interim_subdir"]


def prepare_settings(cfg: dict) -> dict:
    """Örneklemi etkileyen her ayar; biri değişirse örneklem yeniden üretilmeli."""
    return {k: cfg[k] for k in ("seed", "days", "columns", "cleaning", "sampling", "validation")}


def processed_dir(cfg: dict) -> Path:
    """Ayar başına ayrı klasör (ör. cap20000_seed42_01-12to03-11_3f9a1c2e).

    Sondaki özet, sütun/temizlik/doğrulama ayarlarından birini değiştirince eski
    örneklemin sessizce yeniden kullanılmasını önler.
    """
    s = cfg["sampling"]
    digest = hashlib.sha1(json.dumps(prepare_settings(cfg), sort_keys=True).encode()).hexdigest()[:8]
    tag = f"cap{s['max_per_attack']}_seed{cfg['seed']}_{cfg['days']['train']}to{cfg['days']['test']}_{digest}"
    return data_root(cfg) / cfg["paths"]["processed_subdir"] / tag


def scan_settings(cfg: dict) -> dict:
    """Dosya taramasını (tekrar anahtarı, bottom-k havuzu) etkileyen ayarlar.

    Doğrulama, NaN eşiği ya da gün yönü bunlara girmez: o ayarlar değişince
    taramalar yeniden kullanılır, yalnız birleştirme ve bölme yeniden yapılır.
    """
    return {
        "seed": cfg["seed"],
        "exclude_from_model": cfg["columns"]["exclude_from_model"],
        "drop_duplicates": cfg["cleaning"].get("drop_duplicates", True),
        "sampling": cfg["sampling"],
    }


def scan_cache_dir(cfg: dict) -> Path:
    digest = hashlib.sha1(json.dumps(scan_settings(cfg), sort_keys=True).encode()).hexdigest()[:8]
    return data_root(cfg) / cfg["paths"]["processed_subdir"] / "_scan" / digest


def results_dir(cfg: dict) -> Path:
    root = Path(cfg["paths"]["results_dir"]).expanduser()
    return root if root.is_absolute() else (REPO_ROOT / root)
