"""Gün sırası kontrolü (G2.4, K1).

Veri seti makalesi eğitim gününü 12 Ocak, test gününü 11 Mart diye verir; ancak
pcap adları (SAT-03-11-2018, SAT-01-12-2018) GG-AA okunduğunda iki tarih de
cumartesiye düşer ve CSV'lerdeki zaman damgaları test gününün (3 Kasım 2018)
eğitim gününden (1 Aralık 2018) önce kaydedildiğini gösterir. Bu modül gerçek
zaman damgalarından sırayı çıkarır ve bölmenin raporda nasıl adlandırılacağını yazar.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _day_span(manifest: dict) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int]:
    mins = [pd.Timestamp(f["ts_min"]) for f in manifest["files"] if f.get("ts_min")]
    maxs = [pd.Timestamp(f["ts_max"]) for f in manifest["files"] if f.get("ts_max")]
    rows = sum(f["rows"] for f in manifest["files"])
    return (min(mins) if mins else None, max(maxs) if maxs else None, rows)


def verify_days(interim: Path, train_day: str, test_day: str, out_dir: Path) -> dict:
    rows = []
    spans = {}
    for role, day in (("train", train_day), ("test", test_day)):
        manifest = json.loads((Path(interim) / day / "manifest.json").read_text())
        start, end, n = _day_span(manifest)
        spans[role] = (start, end)
        for f in manifest["files"]:
            rows.append({
                "role": role, "day_folder": day, "file": f["file"], "rows": f["rows"],
                "ts_min": f.get("ts_min"), "ts_max": f.get("ts_max"),
                "labels": ";".join(f"{k}={v}" for k, v in sorted(f["labels"].items())),
            })
        rows.append({"role": role, "day_folder": day, "file": "(toplam)", "rows": n,
                     "ts_min": str(start), "ts_max": str(end), "labels": ""})

    train_start, train_end = spans["train"]
    test_start, test_end = spans["test"]
    if None in (train_start, test_start):
        raise ValueError("Zaman damgası okunamadı; ingest çıktısını kontrol et.")
    test_before_train = test_end < train_start
    overlap = not (test_end < train_start or train_end < test_start)
    result = {
        "train_day": train_day,
        "test_day": test_day,
        "train_span": [str(train_start), str(train_end)],
        "test_span": [str(test_start), str(test_end)],
        "train_weekday": train_start.day_name(),
        "test_weekday": test_start.day_name(),
        "test_recorded_before_train": bool(test_before_train),
        "days_between": int(abs((train_start.normalize() - test_start.normalize()).days)),
        "spans_overlap": bool(overlap),
        "split_name_tr": "gün (oturum) bazlı bölme" if test_before_train else "zaman sıralı bölme",
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "day_files.csv", index=False)
    (out_dir / "day_order.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
