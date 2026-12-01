"""Model girdisinin kurulması ve yalnız eğitimde öğrenen temel dönüştürücüler.

Öğrenen her adım (medyan doldurma, sabit/kopya sütun eleme, ölçekleme) sklearn
Pipeline içindedir; böylece `fit` yalnız eğitim kümesini görür (K6) ve bu,
tests/unit/test_leakage.py ile sınanır.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

from ..data import schema


def identifier_columns(cfg: dict) -> list[str]:
    """Yalnız sınama deneyleri için: modele bilerek verilen kimlik sütunları (varsayılan: hiçbiri, K3)."""
    return list((cfg.get("features") or {}).get("include_identifiers") or [])


def model_columns(columns, cfg: dict) -> list[str]:
    cols = schema.feature_candidates(columns, cfg["columns"]["exclude_from_model"])
    extra = [c for c in identifier_columns(cfg) if c in columns and c not in cols]
    return cols + extra


def _encode_identifier(values: pd.Series) -> pd.Series:
    """Kimlik sütununu sayıya çevirir: IP → tamsayı, zaman damgası → epoch saniyesi."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return (values - pd.Timestamp("1970-01-01")).dt.total_seconds()
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce").astype("float64")
    import ipaddress

    def to_int(v):
        try:
            return float(int(ipaddress.ip_address(str(v).strip())))
        except ValueError:
            return np.nan

    uniques = pd.unique(values.dropna())
    return values.map(dict(zip(uniques, map(to_int, uniques)))).astype("float64")


def build_xy(df: pd.DataFrame, cfg: dict, columns: list[str] | None = None):
    """Tabloyu (X, y_ikili, y_tür) üçlüsüne çevirir. Protocol sabit kategorilerle one-hot olur."""
    cols = columns if columns is not None else model_columns(df.columns, cfg)
    X = df[cols].copy()
    for col in identifier_columns(cfg):
        if col in X.columns:
            X[col] = _encode_identifier(X[col])
    for col, categories in (cfg["columns"].get("one_hot") or {}).items():
        if col in X.columns:
            values = X.pop(col)
            for cat in categories:
                X[f"{col}_{cat}"] = (values == cat).fillna(False).astype("float64")
    X = X.astype("float64")
    y_type = df[schema.LABEL].astype(str).to_numpy()
    y = (y_type != schema.BENIGN).astype(np.int8)
    return X, y, y_type


def _nonfinite_to_nan(X):
    arr = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def nonfinite_to_nan() -> FunctionTransformer:
    """±Inf değerleri NaN yapar; ardından gelen medyan doldurma ikisini birlikte ele alır."""
    return FunctionTransformer(_nonfinite_to_nan, feature_names_out="one-to-one")


class DropConstantDuplicate(TransformerMixin, BaseEstimator):
    """Eğitimde sabit kalan ve başka bir sütunun birebir kopyası olan sütunları atar
    (ör. 'Fwd Header Length.1')."""

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = arr.shape[1]
        keep = ~np.all(arr == arr[:1, :], axis=0) if len(arr) else np.zeros(arr.shape[1], bool)
        seen: dict[bytes, int] = {}
        for j in np.flatnonzero(keep):
            col = np.ascontiguousarray(arr[:, j])
            digest = hashlib.blake2b(col.tobytes(), digest_size=16).digest()
            if digest in seen and np.array_equal(arr[:, seen[digest]], col):
                keep[j] = False
            else:
                seen.setdefault(digest, j)
        self.keep_ = keep
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        return np.asarray(X, dtype=np.float64)[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "keep_")
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", [f"x{i}" for i in range(self.n_features_in_)])
        return np.asarray(input_features, dtype=object)[self.keep_]
