"""Ham CSV paketlerini Parquet'e çevirir (G2.3).

Zip açılmadan okunur. Her CSV, sabit satır sayılı parçalar hâlinde
`interim/<gün>/<dosya>.part-NNNN.parquet` olarak yazılır; her parçanın yanında
küçük bir özet (json) durur. İşlem yarıda kesilirse (süre sınırı, uyku,
Ctrl+C) yeniden çalıştırıldığında biten parçalar atlanır ve kaldığı yerden
devam edilir: biten parçaların satır sayısı kadar satır okunmadan geçilir.
Bir dosyanın bütün parçaları bitince dosya manifesti, bir günün bütün
dosyaları bitince gün manifesti yazılır; gün sırası kontrolü (G2.4) bu
manifestten yapılır. `workers` > 1 ise farklı CSV'ler ayrı süreçlerde işlenir.
"""
from __future__ import annotations

import io
import json
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import schema
from ..parallel import run_tasks

log = logging.getLogger(__name__)

DEFAULT_PART_ROWS = 1_000_000


class SkipLines(io.RawIOBase):
    """Başlık satırını tutar, ardından gelen ilk `n_skip` veri satırını hızlıca atlar.

    Deflate akışında ileri sarma yoktur; atlanan bayt yine açılır ama ayrıştırılmaz
    (satır sonları C hızında sayılır). CICFlowMeter CSV'lerinde tırnak içinde satır
    sonu bulunmadığı için satır saymak güvenlidir.
    """

    def __init__(self, raw, n_skip: int, block: int = 1 << 22):
        self._raw = raw
        header = raw.readline()
        tail = b""
        remaining = n_skip
        while remaining > 0:
            data = raw.read(block)
            if not data:
                break
            count = data.count(b"\n")
            if count < remaining:
                remaining -= count
                continue
            pos = -1
            for _ in range(remaining):
                pos = data.index(b"\n", pos + 1)
            tail = data[pos + 1:]
            remaining = 0
        self._buf = header + tail

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self._buf:
            n = min(len(b), len(self._buf))
            b[:n] = self._buf[:n]
            self._buf = self._buf[n:]
            return n
        data = self._raw.read(len(b))
        b[: len(data)] = data
        return len(data)


def _coerce_chunk(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    df.columns = schema.normalize_columns(df.columns)
    df = df.drop(columns=[c for c in schema.DISCARD_COLUMNS if c in df.columns])

    for col in schema.STRING_META:
        if col in df.columns:
            df[col] = df[col].astype("string")
    for col, dtype in schema.INT_META.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round().astype(dtype)
    if schema.TIMESTAMP in df.columns:
        df[schema.TIMESTAMP] = pd.to_datetime(df[schema.TIMESTAMP], format="ISO8601", errors="coerce")

    raw = df.pop(schema.LABEL).astype("string").str.strip()
    meta = set(schema.STRING_META) | set(schema.INT_META) | {schema.TIMESTAMP}
    features = [c for c in df.columns if c not in meta]
    # Akış öznitelikleri float64 kalır (kaynağa sadık); "Infinity" metni inf olarak okunur.
    df[features] = df[features].apply(pd.to_numeric, errors="coerce").astype("float64")

    df[schema.LABEL] = schema.normalize_labels(raw)
    df[schema.LABEL_RAW] = raw
    df[schema.SOURCE_FILE] = source_file
    return df


class _PartStats:
    def __init__(self):
        self.rows = 0
        self.labels: dict[str, int] = {}
        self.labels_raw: dict[str, int] = {}
        self.nonfinite = 0
        self.ts_min = None
        self.ts_max = None

    def update(self, chunk: pd.DataFrame) -> None:
        self.rows += len(chunk)
        for k, v in chunk[schema.LABEL].value_counts(dropna=False).items():
            self.labels[str(k)] = self.labels.get(str(k), 0) + int(v)
        for k, v in chunk[schema.LABEL_RAW].value_counts(dropna=False).items():
            self.labels_raw[str(k)] = self.labels_raw.get(str(k), 0) + int(v)
        num = chunk.select_dtypes("float64").to_numpy()
        self.nonfinite += int((~np.isfinite(num)).any(axis=1).sum())
        if schema.TIMESTAMP in chunk.columns:
            ts = chunk[schema.TIMESTAMP].dropna()
            if len(ts):
                self.ts_min = ts.min() if self.ts_min is None else min(self.ts_min, ts.min())
                self.ts_max = ts.max() if self.ts_max is None else max(self.ts_max, ts.max())

    def to_dict(self) -> dict:
        return {
            "rows": self.rows, "labels": self.labels, "labels_raw": self.labels_raw,
            "rows_with_nan_or_inf": self.nonfinite,
            "ts_min": None if self.ts_min is None else str(self.ts_min),
            "ts_max": None if self.ts_max is None else str(self.ts_max),
        }


def _merge_parts(stem: str, parts: list[dict]) -> dict:
    entry = {"file": stem, "parts": len(parts), "rows": 0, "labels": {}, "labels_raw": {},
             "rows_with_nan_or_inf": 0, "ts_min": None, "ts_max": None}
    for p in parts:
        entry["rows"] += p["rows"]
        entry["rows_with_nan_or_inf"] += p["rows_with_nan_or_inf"]
        for key in ("labels", "labels_raw"):
            for k, v in p[key].items():
                entry[key][k] = entry[key].get(k, 0) + v
        if p["ts_min"]:
            entry["ts_min"] = p["ts_min"] if entry["ts_min"] is None else min(entry["ts_min"], p["ts_min"])
            entry["ts_max"] = p["ts_max"] if entry["ts_max"] is None else max(entry["ts_max"], p["ts_max"])
    return entry


def _ingest_member(zf: zipfile.ZipFile, member: str, out_dir: Path, chunksize: int, part_rows: int,
                   deadline: float | None) -> dict | None:
    """Bir CSV'yi parça parça yazar. Bittiyse dosya manifestini, süre dolduysa None döndürür."""
    stem = Path(member).stem
    entry_path = out_dir / f"{stem}.manifest.json"
    if entry_path.exists():
        return json.loads(entry_path.read_text())

    done = sorted(out_dir.glob(f"{stem}.part-*.json"))
    parts = [json.loads(p.read_text()) for p in done]
    index = len(parts)
    skip = sum(p["rows"] for p in parts)  # parça boyu sonradan değişse de doğru yerden sürer
    if index:
        log.info("%s: %d parça hazır (%s satır), kaldığı yerden devam ediliyor", stem, index, f"{skip:,}")
    else:
        log.info("okunuyor: %s", member)

    def part_paths(i: int) -> tuple[Path, Path, Path]:
        base = f"{stem}.part-{i:04d}"  # with_suffix kullanılmaz: ".part-0000" uzantı sanılır
        return out_dir / f"{base}.parquet.tmp", out_dir / f"{base}.parquet", out_dir / f"{base}.json"

    writer, stats = None, _PartStats()

    def close_part() -> None:
        nonlocal writer, stats, index
        if writer is None:
            return
        writer.close()
        tmp, final, meta = part_paths(index)
        tmp.replace(final)
        meta.write_text(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
        parts.append(stats.to_dict())
        log.info("%s: parça %d yazıldı (%s satır)", stem, index, f"{stats.rows:,}")
        writer, stats, index = None, _PartStats(), index + 1

    with zf.open(member) as raw:
        reader = io.BufferedReader(SkipLines(raw, skip), buffer_size=1 << 20)
        for chunk in pd.read_csv(reader, chunksize=chunksize, low_memory=False):
            if chunk.empty:
                continue
            chunk = _coerce_chunk(chunk, source_file=stem)
            stats.update(chunk)
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(part_paths(index)[0], table.schema, compression="zstd")
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)
            if stats.rows >= part_rows:
                close_part()
                if deadline is not None and time.monotonic() > deadline:
                    return None
        close_part()

    entry = _merge_parts(stem, parts)
    entry_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False))
    log.info("yazıldı: %s (%s satır, %d parça)", stem, f"{entry['rows']:,}", entry["parts"])
    return entry


def _member_task(task: tuple, deadline: float | None) -> dict | None:
    zip_path, member, out_dir, chunksize, part_rows = task
    with zipfile.ZipFile(zip_path) as zf:
        return _ingest_member(zf, member, Path(out_dir), chunksize, part_rows, deadline)


def _plan_day(zip_path: Path, out_dir: Path, chunksize: int, part_rows: int) -> tuple[list[str], list[tuple]]:
    """Günün CSV'lerini ve henüz bitmemiş olanların işlerini (boyutlarıyla) çıkarır."""
    with zipfile.ZipFile(zip_path) as zf:
        sizes = {
            m: zf.getinfo(m).file_size for m in zf.namelist()
            if m.lower().endswith(".csv") and "__macosx" not in m.lower()
        }
    if not sizes:
        raise FileNotFoundError(f"{zip_path} içinde CSV bulunamadı")
    members = sorted(sizes)
    tasks = [
        (sizes[m], (str(zip_path), m, str(out_dir), chunksize, part_rows))
        for m in members if not (out_dir / f"{Path(m).stem}.manifest.json").exists()
    ]
    return members, tasks


def ingest_days(jobs: list[tuple[Path, Path]], chunksize: int = 250_000, part_rows: int = DEFAULT_PART_ROWS,
                deadline: float | None = None, workers: int = 1) -> list[dict] | None:
    """Bir ya da daha çok günün zip paketini (zip, çıktı klasörü) tek iş havuzunda işler.

    Hepsi bittiyse gün manifestlerini, süre dolduysa None döndürür. Süre parça
    sınırlarında denetlenir; süre dolduktan sonra yeni dosyaya başlanmaz. Büyük
    dosyalar önce başlar ki paralelde en uzun iş sona kalmasın.
    """
    if part_rows % chunksize:
        part_rows = (part_rows // chunksize + 1) * chunksize  # parça sınırı okuma parçasına denk gelsin
    plans, sized_tasks = [], []
    for zip_path, out_dir in jobs:
        zip_path, out_dir = Path(zip_path), Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "manifest.json").exists():
            plans.append((zip_path, out_dir, None))
            continue
        members, tasks = _plan_day(zip_path, out_dir, chunksize, part_rows)
        plans.append((zip_path, out_dir, members))
        sized_tasks += tasks
    sized_tasks.sort(key=lambda st: -st[0])
    if run_tasks(_member_task, [t for _, t in sized_tasks], deadline=deadline, workers=workers) is None:
        return None

    manifests = []
    for zip_path, out_dir, members in plans:
        day_manifest = out_dir / "manifest.json"
        if members is None:
            manifests.append(json.loads(day_manifest.read_text()))
            continue
        files = [json.loads((out_dir / f"{Path(m).stem}.manifest.json").read_text()) for m in members]
        manifest = {"zip": zip_path.name, "part_rows": part_rows, "files": files}
        day_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        manifests.append(manifest)
    return manifests


def ingest_zip(zip_path: Path, out_dir: Path, chunksize: int = 250_000, part_rows: int = DEFAULT_PART_ROWS,
               deadline: float | None = None, workers: int = 1) -> dict | None:
    """Tek günün zip paketini işler (bkz. `ingest_days`)."""
    result = ingest_days([(zip_path, out_dir)], chunksize, part_rows, deadline, workers)
    return None if result is None else result[0]


def find_day_zip(raw: Path, day: str) -> Path:
    """raw klasöründe CSV-<gün>.zip dosyasını bulur (ör. CSV-01-12.zip)."""
    candidates = sorted(Path(raw).glob(f"*{day}*.zip"))
    if not candidates:
        raise FileNotFoundError(
            f"{raw} içinde '{day}' gününe ait zip yok. UNB sayfasından CSV-{day}.zip indirip buraya koy."
        )
    return candidates[0]
