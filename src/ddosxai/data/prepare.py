"""Temizlik, tekrar silme, örnekleme ve bölme (G2.5; K2, K4, K5).

Tek geçişte, belleğe sığmayacak kadar büyük günler için:
  1. Her satır için kimlik sütunları dışındaki içerikten (öznitelikler + etiket)
     64 bitlik bir özet hesaplanır; aynı içerik aynı özeti verir → tekrarlar çöker.
  2. Özet tohumla karıştırılır; her sınıfta en küçük k özete sahip tekrarsız
     satırlar tutulur ("bottom-k"). Bu, tekrarsız satırlardan sabit tohumlu
     düzgün rastgele örneklemdir; tam veri hiçbir zaman belleğe alınmaz.
  3. NaN/Inf içeren satırlar ayrı bir havuzda tutulur; sınıfın tekrarsız
     satırlarının eşikten fazlası bozuksa havuzlar birleşir (sonra medyanla
     doldurulur), değilse bozuk satırlar atılır.
Ardından eğitim gününden her sınıfın zaman aralığının sonu doğrulama olarak ayrılır.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import schema
from ..parallel import run_tasks

log = logging.getLogger(__name__)

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _mix(keys: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64 karıştırıcısı: birebir (tekrarsızlığı korur), tohuma göre sıra değiştirir."""
    with np.errstate(over="ignore"):
        z = keys ^ (np.uint64(seed) * _GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def row_keys(frame: pd.DataFrame, key_columns: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(frame[key_columns], index=False).to_numpy(dtype=np.uint64)


class BottomK:
    """En küçük k anahtarlı tekrarsız satırları tutar (k=None → hepsini)."""

    def __init__(self, k: int | None):
        self.k = k
        self.keys = np.empty(0, dtype=np.uint64)
        self.rows: pd.DataFrame | None = None

    def offer(self, keys: np.ndarray, rows: pd.DataFrame) -> None:
        if len(keys) == 0:
            return
        keys, idx = np.unique(keys, return_index=True)  # sıralı ve tekrarsız
        if self.k is not None:
            keys, idx = keys[: self.k], idx[: self.k]
        rows = rows.iloc[idx]
        if self.rows is None:
            self.keys, self.rows = keys, rows.reset_index(drop=True)
            return
        all_keys = np.concatenate([self.keys, keys])
        all_rows = pd.concat([self.rows, rows], ignore_index=True)
        merged, first = np.unique(all_keys, return_index=True)
        if self.k is not None:
            merged, first = merged[: self.k], first[: self.k]
        self.keys, self.rows = merged, all_rows.iloc[first].reset_index(drop=True)

    def merged_with(self, other: "BottomK") -> "BottomK":
        out = BottomK(self.k)
        for pool in (self, other):
            if pool.rows is not None:
                out.offer(pool.keys, pool.rows)
        return out


class DistinctCounter:
    """Tekrarsız anahtar sayacı; bellekte yalnız tekrarsız anahtarlar kalır."""

    def __init__(self, compact_every: int = 5_000_000):
        self.compact_every = compact_every
        self._parts: list[np.ndarray] = []
        self._buffered = 0
        self._unique = np.empty(0, dtype=np.uint64)

    def add(self, keys: np.ndarray) -> None:
        if len(keys):
            self._parts.append(keys)
            self._buffered += len(keys)
        if self._buffered >= self.compact_every:
            self._compact()

    def _compact(self) -> None:
        if self._parts:
            self._unique = np.unique(np.concatenate([self._unique, *self._parts]))
            self._parts, self._buffered = [], 0

    @property
    def count(self) -> int:
        self._compact()
        return int(len(self._unique))


def _day_columns(files: list[Path], cfg: dict):
    columns = [c for c in pq.ParquetFile(files[0]).schema_arrow.names if c != schema.LABEL_RAW]
    features = schema.feature_candidates(columns, cfg["columns"]["exclude_from_model"])
    return columns, features, features + [schema.LABEL]


def scan_file(path: Path, cfg: dict, columns: list[str], key_cols: list[str]) -> dict:
    """Tek bir Parquet dosyasını tarar: sınıf başına sayımlar, tekrarsız anahtarlar ve bottom-k havuzları."""
    seed = int(cfg["seed"])
    cap = cfg["sampling"]["max_per_attack"]
    keep_all_benign = cfg["sampling"].get("keep_all_benign", True)
    dedup = cfg["cleaning"].get("drop_duplicates", True)
    batch_size = int(cfg["ingest"]["chunksize"])
    features = [c for c in key_cols if c != schema.LABEL]

    pools: dict[tuple[str, bool], BottomK] = {}
    uniq: dict[tuple[str, bool], list[np.ndarray]] = {}
    totals: dict[str, dict[str, int]] = {}
    unknown: dict[str, int] = {}
    float_features = None
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        df = batch.to_pandas()
        known = df[schema.LABEL].isin(schema.CANONICAL_LABELS)
        if not known.all():
            for k, v in df.loc[~known, schema.LABEL].value_counts().items():
                unknown[str(k)] = unknown.get(str(k), 0) + int(v)
            df = df.loc[known]
        if float_features is None:
            float_features = [c for c in features if df[c].dtype == "float64"]
        bad = ~np.isfinite(df[float_features].to_numpy()).all(axis=1)
        if dedup:
            keys = row_keys(df, key_cols)
        else:  # tekrar silme kapalıysa her satır benzersiz sayılır (dosya adı + satır sırası)
            keys = pd.util.hash_pandas_object(
                pd.Series(np.arange(offset, offset + len(df))).astype(str) + "@" + path.name, index=False
            ).to_numpy(dtype=np.uint64)
        offset += len(df)
        keys = _mix(keys, seed)
        labels = df[schema.LABEL].to_numpy()
        for cls in pd.unique(labels):
            in_cls = labels == cls
            stats = totals.setdefault(cls, {"rows_total": 0, "rows_nonfinite": 0})
            stats["rows_total"] += int(in_cls.sum())
            stats["rows_nonfinite"] += int((in_cls & bad).sum())
            k = None if (cls == schema.BENIGN and keep_all_benign) else cap
            for is_bad in (False, True):
                pos = np.flatnonzero(in_cls & (bad if is_bad else ~bad))
                if len(pos) == 0:
                    continue
                u, first = np.unique(keys[pos], return_index=True)
                uniq.setdefault((cls, is_bad), []).append(u)
                if k is not None:  # yalnız havuza girebilecek adayların satırları kopyalanır
                    u, first = u[:k], first[:k]
                pools.setdefault((cls, is_bad), BottomK(k)).offer(u, df.iloc[pos[first]])
    return {
        "totals": totals, "unknown": unknown, "pools": pools,
        "uniq": {key: np.unique(np.concatenate(parts)) for key, parts in uniq.items()},
    }


def _source_stamp(path: Path) -> dict:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _save_scan(scan: dict, folder: Path, stamp: dict) -> None:
    tmp = folder.with_name(folder.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    frames = []
    for (cls, is_bad), pool in scan["pools"].items():
        if pool.rows is None:
            continue
        frame = pool.rows.copy()
        frame["_key"] = pool.keys
        frame["_bad"] = is_bad
        frames.append(frame)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(tmp / "pools.parquet", index=False)
    np.savez(tmp / "uniq.npz", **{f"{cls}|{int(b)}": arr for (cls, b), arr in scan["uniq"].items()})
    # meta.json en son yazılır: varlığı taramanın tamamlandığını gösterir.
    (tmp / "meta.json").write_text(json.dumps(
        {"source": stamp, "totals": scan["totals"], "unknown": scan["unknown"], "has_pools": bool(frames)},
        ensure_ascii=False))
    tmp.replace(folder)


def _load_scan(folder: Path, cfg: dict) -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    cap = cfg["sampling"]["max_per_attack"]
    keep_all_benign = cfg["sampling"].get("keep_all_benign", True)
    pools: dict[tuple[str, bool], BottomK] = {}
    if meta.get("has_pools", True) and (folder / "pools.parquet").exists():
        frame = pd.read_parquet(folder / "pools.parquet")
        for (cls, is_bad), part in frame.groupby([schema.LABEL, "_bad"], sort=False):
            k = None if (cls == schema.BENIGN and keep_all_benign) else cap
            pool = BottomK(k)
            pool.offer(part["_key"].to_numpy(dtype=np.uint64),
                       part.drop(columns=["_key", "_bad"]).reset_index(drop=True))
            pools[(cls, bool(is_bad))] = pool
    with np.load(folder / "uniq.npz") as z:
        uniq = {(name.rsplit("|", 1)[0], name.rsplit("|", 1)[1] == "1"): z[name] for name in z.files}
    return {"totals": meta["totals"], "unknown": meta["unknown"], "pools": pools, "uniq": uniq,
            "source": meta["source"]}


def _scan_task(task: tuple, deadline: float | None) -> bool:
    """Bir dosyayı tarayıp sonucu önbelleğe yazar (dosya taraması bölünmez)."""
    path, cfg, columns, key_cols, folder, stamp = task
    log.info("taranıyor: %s", Path(path).name)
    _save_scan(scan_file(Path(path), cfg, columns, key_cols), Path(folder), stamp)
    return True


def _plan_day(day_dir: Path, cfg: dict, cache_dir: Path) -> tuple[list[Path], dict, list[tuple]]:
    """Günün dosyalarını, her birinin önbellek klasörünü ve henüz taranmamışların işlerini çıkarır."""
    files = sorted(Path(day_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{day_dir} içinde Parquet yok; önce `ingest` çalıştır.")
    columns, _, key_cols = _day_columns(files, cfg)
    folders, tasks = {}, []
    for path in files:
        stamp = _source_stamp(path)
        # Klasör adı kaynağın boyutunu ve zamanını taşır: dosya değişirse eski tarama kullanılmaz.
        folder = Path(cache_dir) / f"{path.stem}.{stamp['size']}.{stamp['mtime_ns']}"
        folders[path] = folder
        if not (folder / "meta.json").exists():
            tasks.append((str(path), cfg, columns, key_cols, str(folder), stamp))
    return files, folders, tasks


class _DayAccumulator:
    """Dosya taramalarını birleştirir: havuzlar k ile sınırlı kalır, anahtarlar sonda sayılır."""

    def __init__(self):
        self.pools: dict[tuple[str, bool], BottomK] = {}
        self.uniq: dict[tuple[str, bool], list[np.ndarray]] = {}
        self.totals: dict[str, dict[str, int]] = {}
        self.unknown: dict[str, int] = {}

    def add(self, scan: dict) -> None:
        for cls, t in scan["totals"].items():
            agg = self.totals.setdefault(cls, {"rows_total": 0, "rows_nonfinite": 0})
            agg["rows_total"] += t["rows_total"]
            agg["rows_nonfinite"] += t["rows_nonfinite"]
        for k, v in scan["unknown"].items():
            self.unknown[k] = self.unknown.get(k, 0) + v
        for key, pool in scan["pools"].items():
            if pool.rows is not None:
                self.pools.setdefault(key, BottomK(pool.k)).offer(pool.keys, pool.rows)
        for key, arr in scan["uniq"].items():
            self.uniq.setdefault(key, []).append(arr)

    def result(self, cfg: dict, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        threshold = cfg["cleaning"]["impute_if_class_loss_above"]
        counts = {key: int(len(np.unique(np.concatenate(parts)))) for key, parts in self.uniq.items()}
        samples, report = [], []
        for cls in sorted(self.totals):
            clean_pool = self.pools.get((cls, False), BottomK(None))
            bad_pool = self.pools.get((cls, True), BottomK(None))
            n_clean, n_bad = counts.get((cls, False), 0), counts.get((cls, True), 0)
            unique_total = n_clean + n_bad
            loss = n_bad / unique_total if unique_total else 0.0
            policy = "impute" if loss > threshold else "drop"
            chosen = clean_pool.merged_with(bad_pool) if policy == "impute" else clean_pool
            if chosen.rows is not None:
                samples.append(chosen.rows)
            report.append({
                "class": cls,
                **self.totals[cls],
                "rows_unique": unique_total,
                "rows_unique_nonfinite": n_bad,
                "nonfinite_share_unique": round(loss, 6),
                "nonfinite_policy": policy,
                "rows_unique_kept": unique_total if policy == "impute" else n_clean,
                "sampled": 0 if chosen.rows is None else len(chosen.rows),
            })
        sample = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame(columns=columns)
        report_df = pd.DataFrame(report)
        if self.unknown:
            log.warning("bilinmeyen etiketli satırlar atıldı: %s", self.unknown)
            report_df.attrs["unknown_labels"] = dict(self.unknown)
        return sample, report_df


def _merge_day(files: list[Path], folders: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns, _, _ = _day_columns(files, cfg)
    acc = _DayAccumulator()
    for path in files:
        acc.add(_load_scan(folders[path], cfg))
    return acc.result(cfg, columns)


def sample_day(day_dir: Path, cfg: dict, cache_dir: Path | None = None, deadline: float | None = None,
               workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Bir günün Parquet dosyalarından tekrarsız ve sınırlı örneklem çıkarır.

    `cache_dir` verilirse her dosyanın tarama sonucu oraya yazılır; yarıda kalan bir
    çalışma tekrarlandığında taranmış dosyalar atlanır. Süre (`deadline`) dosyalar
    bitmeden dolarsa None döner. Önbelleksiz kullanımda her şey bellekte birleşir.
    """
    if cache_dir is None:
        files = sorted(Path(day_dir).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"{day_dir} içinde Parquet yok; önce `ingest` çalıştır.")
        columns, _, key_cols = _day_columns(files, cfg)
        acc = _DayAccumulator()
        for path in files:
            acc.add(scan_file(path, cfg, columns, key_cols))
        return acc.result(cfg, columns)
    files, folders, tasks = _plan_day(day_dir, cfg, cache_dir)
    if run_tasks(_scan_task, tasks, deadline=deadline, workers=workers) is None:
        return None
    return _merge_day(files, folders, cfg)


def time_tail_split(df: pd.DataFrame, fraction: float, by: str = "time") -> tuple[pd.DataFrame, pd.DataFrame]:
    """K2: her sınıf için zaman aralığının sonunu doğrulamaya ayırır."""
    is_val = np.zeros(len(df), dtype=bool)
    ts = df[schema.TIMESTAMP]
    labels = df[schema.LABEL].to_numpy()
    for cls in pd.unique(labels):
        pos = np.flatnonzero(labels == cls)
        t = ts.iloc[pos]
        valid = t.notna().to_numpy()
        if valid.sum() < 2:
            continue
        if by == "time":
            t_min, t_max = t.min(), t.max()
            cutoff = t_min + (t_max - t_min) * (1 - fraction)
            chosen = valid & (t >= cutoff).to_numpy() & (t_max > t_min)
        elif by == "rows":
            order = t.rank(method="first").to_numpy()
            chosen = valid & (order > np.ceil((1 - fraction) * valid.sum()))
        else:
            raise ValueError(f"validation.by bilinmiyor: {by}")
        is_val[pos[chosen]] = True
    return df.loc[~is_val].reset_index(drop=True), df.loc[is_val].reset_index(drop=True)


def prepare(cfg: dict, interim: Path, out_dir: Path, checks_dir: Path,
            deadline: float | None = None, workers: int = 1, scan_dir: Path | None = None) -> dict | None:
    """Eğitim ve test günlerinden örneklem çıkarır, eğitim/doğrulama/test olarak yazar.

    Önce iki günün taranmamış dosyaları taranır (önbelleğe), sonra birleştirilir.
    Süre dolarsa None döner; yeniden çalıştırıldığında taranmış dosyalar atlanır.
    `scan_dir` verilmezse tarama önbelleği `out_dir/_scan` altında tutulur.
    """
    out_dir, checks_dir = Path(out_dir), Path(checks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks_dir.mkdir(parents=True, exist_ok=True)
    train_day, test_day = cfg["days"]["train"], cfg["days"]["test"]
    scan_root = Path(scan_dir) if scan_dir is not None else out_dir / "_scan"

    plans = {day: _plan_day(Path(interim) / day, cfg, scan_root / day) for day in (train_day, test_day)}
    tasks = [t for day in (train_day, test_day) for t in plans[day][2]]
    tasks.sort(key=lambda t: -t[5]["size"])  # büyük dosya önce
    if tasks:
        if run_tasks(_scan_task, tasks, deadline=deadline, workers=workers) is None:
            return None
        if deadline is not None and time.monotonic() > deadline:
            return None  # birleştirme bir sonraki çağrıda, taze süreyle yapılır
    results = {day: _merge_day(plans[day][0], plans[day][1], cfg) for day in (train_day, test_day)}
    (train_sample, train_report), (test_sample, test_report) = results[train_day], results[test_day]
    train_sample[schema.DAY] = train_day
    test_sample[schema.DAY] = test_day
    train, val = time_tail_split(train_sample, cfg["validation"]["fraction"], cfg["validation"]["by"])

    for name, frame in (("train", train), ("val", val), ("test", test_sample)):
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    tag = out_dir.name
    train_report.to_csv(checks_dir / f"cleaning_{tag}_{train_day}.csv", index=False)
    test_report.to_csv(checks_dir / f"cleaning_{tag}_{test_day}.csv", index=False)

    counts = (
        pd.concat([
            train[schema.LABEL].value_counts().rename("train"),
            val[schema.LABEL].value_counts().rename("val"),
            test_sample[schema.LABEL].value_counts().rename("test"),
        ], axis=1).fillna(0).astype(int).rename_axis("class").reset_index()
    )
    counts.to_csv(checks_dir / f"split_counts_{tag}.csv", index=False)
    summary = {
        "tag": tag,
        "train_rows": len(train), "val_rows": len(val), "test_rows": len(test_sample),
        "unknown_labels": {**train_report.attrs.get("unknown_labels", {}),
                           **test_report.attrs.get("unknown_labels", {})},
        "settings": {k: cfg[k] for k in ("seed", "days", "columns", "cleaning", "sampling", "validation")},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
