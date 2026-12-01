"""İki sonuç klasörünü karşılaştırır (ör. Docker ve doğal ortam).

Her `e0*/` altındaki CSV dosyası anahtar sütunlarla (model, bölme, k, tür…) eşleştirilir ve her
sayısal sütun için iki taraf arasındaki en büyük mutlak fark model başına yazılır. Aynı kodun
farklı ortamlarda aynı sonucu verip vermediğini gösterir.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KEY_COLUMNS = ("model", "split", "k", "held_out", "type", "feature", "class")
OUTPUT_COLUMNS = ["file", "model", "column", "max_abs_diff", "rows_a", "rows_b", "rows_matched"]


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for col in KEY_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)  # "5" ile "all" aynı türde eşleşsin
    return frame


def _keys(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c in KEY_COLUMNS or not pd.api.types.is_numeric_dtype(frame[c])]


def compare_folders(a: Path, b: Path) -> pd.DataFrame:
    a, b = Path(a), Path(b)
    names = sorted({p.relative_to(root).as_posix() for root in (a, b) for p in root.glob("e0*/*.csv")})
    rows = []
    for name in names:
        da = _read(a / name) if (a / name).exists() else pd.DataFrame()
        db = _read(b / name) if (b / name).exists() else pd.DataFrame()
        sizes = {"rows_a": len(da), "rows_b": len(db)}
        keys = [k for k in _keys(da) if k in db.columns]
        merged = da.merge(db, on=keys, suffixes=("_a", "_b")) if keys else pd.DataFrame()
        if merged.empty:
            rows.append({"file": name, "model": "", "column": "", "max_abs_diff": float("nan"),
                         **sizes, "rows_matched": 0})
            continue
        groups = merged["model"] if "model" in merged.columns else pd.Series("", index=merged.index)
        for col in [c for c in da.columns if c not in _keys(da) and c in db.columns]:
            diff = (pd.to_numeric(merged[f"{col}_a"], errors="coerce")
                    - pd.to_numeric(merged[f"{col}_b"], errors="coerce")).abs()
            for model, value in diff.groupby(groups).max().items():
                rows.append({"file": name, "model": model, "column": col, "max_abs_diff": value,
                             **sizes, "rows_matched": len(merged)})
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
