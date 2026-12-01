"""Deney çalıştırıcı: bir yaml dosyası → sonuç CSV'leri.

Her deney `results/<ad>/` altına metrics.csv, per_type.csv, config_resolved.yaml
ve run_info.json yazar. Rapordaki tablo ve grafikler yalnız bu CSV'lerden üretilir.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from . import config as C
from .data import schema
from .eval.metrics import binary_metrics, measure_latency, per_type_rates, subset_metrics
from .features.basic import build_xy, model_columns
from .models.zoo import make_pipeline

log = logging.getLogger(__name__)

_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "lightgbm", "shap", "imbalanced-learn")


def _cpu_model(cpuinfo: Path = Path("/proc/cpuinfo")) -> str | None:
    """Karar süreleri donanıma bağlı olduğu için işlemci adı da kaydedilir.

    Apple Silicon üzerindeki Docker'da /proc/cpuinfo işlemci adını vermez; o zaman
    scripts/docker_run.sh'in ilettiği DDOSXAI_HOST_CPU, o da yoksa mimari adı yazılır.
    """
    import os
    import subprocess

    try:
        if platform.system() == "Darwin":
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip()
            if name:
                return name
        else:
            for line in cpuinfo.read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001 - yalnız bilgi amaçlı
        pass
    return os.environ.get("DDOSXAI_HOST_CPU") or platform.machine() or None


def archive_results(results_root: Path, stamp: str | None = None) -> Path | None:
    """Deney klasörlerini (e0*) silmeden `_onceki/<zaman>/` altına taşır.

    Baştan çalıştırmada (Docker'daki `all`) devam modu başka bir ortamın eski ya da yarım
    sonuçlarını kullanmasın diye. Taşınacak klasör yoksa hiçbir şey yapmaz.
    """
    found = sorted(p for p in Path(results_root).glob("e0*") if p.is_dir())
    if not found:
        return None
    dest = Path(results_root) / "_onceki" / (stamp or time.strftime("%Y%m%d-%H%M%S"))
    dest.mkdir(parents=True)  # var olan bir arşivle asla birleştirme
    for path in found:
        path.rename(dest / path.name)
    return dest


def _versions() -> dict:
    import os

    out = {"python": platform.python_version(), "platform": platform.platform(),
           "cpu": _cpu_model(), "cpu_count": os.cpu_count()}
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def load_splits(cfg: dict) -> dict[str, pd.DataFrame]:
    folder = C.processed_dir(cfg)
    missing = [n for n in ("train", "val", "test") if not (folder / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"{folder} içinde {missing} yok; önce `prepare` çalıştır.")
    return {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("train", "val", "test")}


def selected_columns(cfg: dict) -> list[str] | None:
    """`features.columns_from` verilmişse seçilmiş öznitelik listesi (one-hot sonrası adlarla)."""
    spec = (cfg.get("features") or {}).get("columns_from")
    if not spec:
        return None
    path = Path(spec)
    if not path.is_absolute():
        path = C.results_dir(cfg) / path
    if not path.exists():
        raise FileNotFoundError(f"{path} yok; önce öznitelik seçimi deneyini (e03) çalıştır.")
    return list(json.loads(path.read_text())["features"])


def prepare_data(cfg: dict) -> tuple[dict, dict, list[str]]:
    """Bölmeleri okur ve (X, y_ikili, y_tür) üçlülerine çevirir; seçim varsa sütunları daraltır."""
    splits = load_splits(cfg)
    columns = model_columns(splits["train"].columns, cfg)
    data = {k: build_xy(v, cfg, columns) for k, v in splits.items()}
    chosen = selected_columns(cfg)
    if chosen is not None:
        missing = [c for c in chosen if c not in data["train"][0].columns]
        if missing:
            raise KeyError(f"Seçilmiş öznitelikler veride yok: {missing}")
        data = {k: (X[chosen], y, t) for k, (X, y, t) in data.items()}
    return splits, data, columns


def best_params(cfg: dict, source: str | None = None) -> dict:
    """Önceki bir deneyin doğrulamaya göre seçtiği model ayarları (yoksa boş)."""
    source = source or (cfg.get("features") or {}).get("params_from")
    if not source:
        return {}
    path = Path(source)
    if not path.is_absolute():
        path = C.results_dir(cfg) / path
    return json.loads(path.read_text()) if path.exists() else {}


def fit_with_grid(model_name: str, cfg: dict, X_train, y_train, X_val, y_val, base: dict | None = None):
    """Ayar adaylarını eğitimde öğrenip doğrulama makro F1'ine göre en iyisini seçer.

    Eşitlikte listedeki ilk (en sade) ayar kalır. Test kümesi bu seçimde kullanılmaz.
    """
    grid = (cfg.get("model_grid") or {}).get(model_name) or [{}]
    best = None
    for params in grid:
        merged = {**(base or {}), **(cfg.get("model_params") or {}).get(model_name, {}), **(params or {})}
        pipe = make_pipeline(model_name, cfg, merged or None)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        seconds = time.perf_counter() - t0
        val_f1 = binary_metrics(y_val, pipe.predict(X_val))["macro_f1"] if len(X_val) else float("nan")
        log.info("%s %s → doğrulama makro F1 %.4f (%.1f sn)", model_name, merged or "varsayılan", val_f1, seconds)
        if best is None or val_f1 > best["val_f1"] + 1e-9:
            best = {"pipe": pipe, "params": merged, "val_f1": val_f1, "seconds": seconds}
    best["grid_size"] = len(grid)
    return best


def write_run_files(cfg: dict, out_dir: Path, splits: dict, n_columns: int, models: list[str] | None = None) -> None:
    resolved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    if models is not None:
        resolved["models"] = models
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False))
    info = {
        "experiment": cfg["name"],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_tag": C.processed_dir(cfg).name,
        "rows": {k: int(len(v)) for k, v in splits.items()},
        "n_model_columns": n_columns,
        "versions": _versions(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))


def run_experiment(cfg: dict, merge: bool = False) -> pd.DataFrame:
    name = cfg["name"]
    out_dir = C.results_dir(cfg) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, data, columns = prepare_data(cfg)
    X_train, y_train, _ = data["train"]
    X_val, y_val, _ = data["val"]
    unseen = cfg["evaluation"]["unseen_type"]
    inherited = best_params(cfg)

    metric_rows, type_rows, chosen = [], [], {}
    for model_name in cfg["models"]:
        log.info("%s eğitiliyor (%s satır, %s öznitelik)", model_name, len(X_train), X_train.shape[1])
        best = fit_with_grid(model_name, cfg, X_train, y_train, X_val, y_val, inherited.get(model_name))
        pipe = best["pipe"]
        chosen[model_name] = best["params"]
        used = len(pipe[:-1].get_feature_names_out(list(X_train.columns)))

        for split in ("val", "test"):
            X, y, y_type = data[split]
            if len(X) == 0:
                continue
            y_pred = pipe.predict(X)
            row = {"model": model_name, "split": split, **binary_metrics(y, y_pred)}
            row.update(subset_metrics(y_type, y_pred, {unseen, schema.BENIGN}, prefix=unseen.lower()))
            row.update({"fit_seconds": round(best["seconds"], 3), "n_features_in": X.shape[1],
                        "n_features_used": used, "params": json.dumps(best["params"], sort_keys=True),
                        "grid_size": best["grid_size"]})
            if split == "test":
                row.update(measure_latency(pipe, X, cfg["evaluation"]["latency_single_rows"], cfg["seed"]))
            metric_rows.append(row)
            rates = per_type_rates(y_type, y_pred)
            rates.insert(0, "split", split)
            rates.insert(0, "model", model_name)
            type_rows.append(rates)

    metrics = pd.DataFrame(metric_rows)
    per_type = pd.concat(type_rows, ignore_index=True)
    params_path = out_dir / "best_params.json"
    if merge:  # yalnız bazı modeller yeniden çalıştırıldı: diğer modellerin satırları korunur
        for file_name, frame in (("metrics.csv", "metrics"), ("per_type.csv", "per_type")):
            path = out_dir / file_name
            if path.exists():
                old = pd.read_csv(path)
                old = old[~old["model"].isin(cfg["models"])]
                new = metrics if frame == "metrics" else per_type
                merged = pd.concat([old, new], ignore_index=True)
                if frame == "metrics":
                    metrics = merged
                else:
                    per_type = merged
        if params_path.exists():
            chosen = {**json.loads(params_path.read_text()), **chosen}
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    per_type.to_csv(out_dir / "per_type.csv", index=False)
    params_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False, sort_keys=True))
    write_run_files(cfg, out_dir, splits, len(columns), models=list(dict.fromkeys(metrics["model"])))
    return metrics
