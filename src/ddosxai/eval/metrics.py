"""Ölçütler (K7) ve karar süresi ölçümü.

Not: F1 ve kesinlik, test kümesindeki saldırı/normal oranına bağlıdır; bu oran
örnekleme sınırıyla değişir. Yanlış pozitif oranı (FPR) ve tür başına tespit
oranı bu orandan bağımsızdır; literatürle kıyasta ikisi de raporlanmalı.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ..data import schema


def binary_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1.mean()),
        "attack_precision": float(prec[1]),
        "attack_recall": float(rec[1]),
        "attack_f1": float(f1[1]),
        "benign_f1": float(f1[0]),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def subset_metrics(y_type, y_pred, types: set[str], prefix: str) -> dict:
    """Ör. PortMap + normal trafik alt kümesinde ikili ölçütler ([6] ile kıyas için)."""
    y_type = np.asarray(y_type)
    mask = np.isin(y_type, list(types))
    if not mask.any() or not np.isin(y_type[mask], list(types - {schema.BENIGN})).any():
        return {}
    m = binary_metrics((y_type[mask] != schema.BENIGN).astype(int), np.asarray(y_pred)[mask])
    return {f"{prefix}_{k}": m[k] for k in ("macro_f1", "attack_f1", "attack_recall", "n")}


def per_type_rates(y_type, y_pred) -> pd.DataFrame:
    """Tür başına 'saldırı' denen oran: saldırı türlerinde tespit oranı, normalde FPR."""
    frame = pd.DataFrame({"type": np.asarray(y_type), "pred_attack": np.asarray(y_pred).astype(int)})
    out = frame.groupby("type")["pred_attack"].agg(n="size", predicted_attack="sum").reset_index()
    out["rate"] = out["predicted_attack"] / out["n"]
    return out


def measure_latency(pipe, X: pd.DataFrame, n_single: int, seed: int) -> dict:
    """Akış başına karar süresi: toplu tahmin ve tek tek tahmin (n_jobs=1, hat yükü dahil)."""
    t0 = time.perf_counter()
    pipe.predict(X)
    batch_ms = (time.perf_counter() - t0) / max(len(X), 1) * 1000

    estimator = pipe[-1]
    old_jobs = estimator.get_params().get("n_jobs")
    if old_jobs is not None:
        estimator.set_params(n_jobs=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_single, len(X)), replace=False)
    times = []
    for i in idx:
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        pipe.predict(row)
        times.append(time.perf_counter() - t0)
    if old_jobs is not None:
        estimator.set_params(n_jobs=old_jobs)
    times_ms = np.asarray(times) * 1000
    return {
        "latency_batch_ms_per_flow": float(batch_ms),
        "latency_single_ms_median": float(np.median(times_ms)) if len(times_ms) else float("nan"),
        "latency_single_ms_p95": float(np.percentile(times_ms, 95)) if len(times_ms) else float("nan"),
    }
