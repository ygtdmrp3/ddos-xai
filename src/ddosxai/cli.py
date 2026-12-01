"""Komut satırı: python -m ddosxai <komut>

  ingest       ham zip → Parquet (G2.3)
  verify-days  gün sırasını zaman damgasından doğrula (G2.4, K1)
  prepare      temizlik, tekrar silme, örnekleme, bölme (G2.5)
  run          bir deney yaml'ını çalıştır (G2.6+)
  smoke        sentetik veriyle uçtan uca deneme (gerçek veri gerekmez)
  archive      önceki deney sonuçlarını results/_onceki/<zaman>/ altına taşı (silmez)
  compare      iki sonuç klasörünü karşılaştır (ör. Docker ve doğal ortam)
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import config as C
from .data.ingest import DEFAULT_PART_ROWS, find_day_zip, ingest_days
from .data.prepare import prepare
from .data.verify_days import verify_days
from .experiment import archive_results, run_experiment
from .parallel import LOG_FORMAT

log = logging.getLogger("ddosxai")

SUMMARY_COLUMNS = ["model", "split", "macro_f1", "attack_recall", "fpr", "portmap_attack_recall",
                   "n_features_used", "fit_seconds", "latency_batch_ms_per_flow", "latency_single_ms_median"]


INCOMPLETE = 3  # süre doldu; aynı komut tekrar çalıştırılınca kaldığı yerden devam eder


def _deadline(max_seconds: float | None) -> float | None:
    return time.monotonic() + max_seconds if max_seconds else None


def _incomplete(step: str) -> None:
    print(f"\n→ {step}: süre doldu, biten kısım kaydedildi. Aynı komutu tekrar çalıştırınca kaldığı yerden devam eder.")


def _workers(cfg: dict, workers: int | None) -> int:
    return int(workers or cfg.get("runtime", {}).get("workers", 1))


def cmd_ingest(cfg: dict, max_seconds: float | None = None, workers: int | None = None) -> bool:
    raw = C.raw_dir(cfg)
    jobs = [(find_day_zip(raw, day), C.interim_dir(cfg) / day) for day in (cfg["days"]["train"], cfg["days"]["test"])]
    done = ingest_days(jobs, chunksize=int(cfg["ingest"]["chunksize"]),
                       part_rows=int(cfg["ingest"].get("part_rows", DEFAULT_PART_ROWS)),
                       deadline=_deadline(max_seconds), workers=_workers(cfg, workers))
    if done is None:
        _incomplete("ingest")
        return False
    return True


def cmd_verify_days(cfg: dict) -> dict:
    result = verify_days(C.interim_dir(cfg), cfg["days"]["train"], cfg["days"]["test"],
                         C.results_dir(cfg) / "data_checks")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["test_recorded_before_train"]:
        print(f"\n→ Test günü eğitim gününden {result['days_between']} gün önce kaydedilmiş. "
              f"Raporda bölmenin adı: '{result['split_name_tr']}' (K1).")
    return result


def cmd_prepare(cfg: dict, max_seconds: float | None = None, workers: int | None = None) -> dict | None:
    summary = prepare(cfg, C.interim_dir(cfg), C.processed_dir(cfg), C.results_dir(cfg) / "data_checks",
                      deadline=_deadline(max_seconds), workers=_workers(cfg, workers),
                      scan_dir=C.scan_cache_dir(cfg))
    if summary is None:
        _incomplete("prepare")
        return None
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2, ensure_ascii=False))
    return summary


def cmd_run(cfg: dict, merge: bool = False) -> pd.DataFrame:
    metrics = run_experiment(cfg, merge=merge)
    cols = [c for c in SUMMARY_COLUMNS if c in metrics.columns]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(metrics[cols].to_string(index=False))
    print(f"\nSonuçlar: {C.results_dir(cfg) / cfg['name']}")
    return metrics


def cmd_archive(cfg: dict) -> int:
    dest = archive_results(C.results_dir(cfg))
    print(f"Önceki deney sonuçları taşındı (silinmedi): {dest}" if dest else "Taşınacak önceki deney sonucu yok.")
    return 0


def cmd_compare(a: str, b: str, out: str) -> int:
    from .compare import compare_folders

    table = compare_folders(Path(a), Path(b))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{len(table)} satır yazıldı: {out}")
    print(table.sort_values("max_abs_diff", ascending=False).head(10).to_string(index=False))
    return 0


def cmd_smoke(keep: str | None) -> int:
    import os

    from .synth import make_synthetic

    os.environ.pop("DDOSXAI_DATA", None)  # sentetik veri yalnız geçici klasöre yazılır
    root = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="ddosxai_smoke_"))
    overrides = {
        "paths": {"data_root": str(root / "data"), "results_dir": str(root / "results")},
        "ingest": {"chunksize": 2000},   # parça parça okumayı küçük veride de sına
        "sampling": {"max_per_attack": 600},
        "evaluation": {"latency_single_rows": 50},
    }
    base = C.load_config(overrides=overrides)
    make_synthetic(C.raw_dir(base))
    cmd_ingest(base)
    cmd_verify_days(base)
    cmd_prepare(base)
    exp = C.load_config(C.REPO_ROOT / "experiments" / "part2" / "e01_baseline.yaml", overrides=overrides)
    metrics = cmd_run(exp)
    test_f1 = metrics.loc[metrics["split"] == "test", "macro_f1"].min()
    print(f"\nDuman testi tamam: sentetik veride tüm hat çalıştı (en düşük test makro F1 = {test_f1:.3f}). "
          "Bu sayı gerçek başarımı göstermez.")
    if keep:
        print(f"Çıktılar: {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ddosxai", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "verify-days", "prepare"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(C.DEFAULT_CONFIG))
        if name != "verify-days":
            p.add_argument("--max-seconds", type=float, default=None,
                           help="bu süre dolunca biten kısmı kaydedip dur (sonra tekrar çalıştır)")
            p.add_argument("--workers", type=int, default=None,
                           help="paralel süreç sayısı (varsayılan: runtime.workers)")
    p_run = sub.add_parser("run")
    p_run.add_argument("experiment", help="ör. experiments/part2/e01_baseline.yaml")
    p_run.add_argument("--models", default=None,
                       help="yalnız bu modeller (virgülle); sonuçlar mevcut dosyalarla birleştirilir")
    p_archive = sub.add_parser("archive")
    p_archive.add_argument("--config", default=str(C.DEFAULT_CONFIG))
    p_compare = sub.add_parser("compare")
    p_compare.add_argument("a", help="birinci sonuç klasörü (ör. results)")
    p_compare.add_argument("b", help="ikinci sonuç klasörü (ör. results/_mac_yerel)")
    p_compare.add_argument("--out", required=True, help="yazılacak CSV dosyası")
    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--keep", default=None, help="çıktıları silmeden bu klasöre yaz")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format=LOG_FORMAT, datefmt="%H:%M:%S")
    if args.command == "smoke":
        return cmd_smoke(args.keep)
    if args.command == "compare":
        return cmd_compare(args.a, args.b, args.out)
    if args.command == "run":
        cfg = C.load_config(args.experiment)
        if args.models:
            cfg["models"] = [m.strip() for m in args.models.split(",") if m.strip()]
        kind = cfg.get("kind", "standard")
        if kind == "standard":
            cmd_run(cfg, merge=bool(args.models))
        else:
            from .literature import RUNNERS as LITERATURE_RUNNERS
            from .rules import RUNNERS as RULE_RUNNERS
            from .studies import RUNNERS

            result = {**RUNNERS, **LITERATURE_RUNNERS, **RULE_RUNNERS}[kind](cfg)
            shown = result if isinstance(result, dict) else result.round(4).to_string(index=False)
            print(json.dumps(shown, indent=2, ensure_ascii=False) if isinstance(shown, dict) else shown)
            print(f"\nSonuçlar: {C.results_dir(cfg) / cfg['name']}")
        return 0
    cfg = C.load_config(args.config)
    if args.command == "archive":
        return cmd_archive(cfg)
    if args.command == "ingest":
        return 0 if cmd_ingest(cfg, args.max_seconds, args.workers) else INCOMPLETE
    if args.command == "prepare":
        return 0 if cmd_prepare(cfg, args.max_seconds, args.workers) is not None else INCOMPLETE
    cmd_verify_days(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
