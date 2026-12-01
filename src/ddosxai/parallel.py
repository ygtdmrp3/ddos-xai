"""Süre sınırlı, isteğe bağlı paralel iş yürütücü (ingest ve prepare kullanır).

Her iş `fn(task, deadline)` biçiminde çağrılır ve sonucunu ya da süre dolduğu
için yarıda bıraktıysa None döndürür. Süre dolduktan sonra başlayacak işler hiç
başlatılmaz; yalnız ilk `workers` iş her koşulda başlar. Böylece süre ne kadar
kısa olursa olsun her çağrı en az bir adım ilerler ve aynı komut tekrar tekrar
çalıştırılarak iş bitirilebilir.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Sequence

LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def _init_worker(level: int) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")


def _call(fn: Callable[[Any, float | None], Any], task: Any, deadline: float | None, must_start: bool):
    if not must_start and deadline is not None and time.monotonic() > deadline:
        return None
    return fn(task, deadline)


def run_tasks(fn: Callable[[Any, float | None], Any], tasks: Sequence[Any],
              deadline: float | None = None, workers: int = 1) -> list | None:
    """İşleri sırayla ya da `workers` süreçte yürütür.

    Hepsi bittiyse sonuç listesini, en az biri süre yüzünden bitmediyse None döndürür.
    `fn` ve işler modül düzeyinde tanımlı ve pickle'lanabilir olmalıdır (spawn).
    """
    tasks = list(tasks)
    if not tasks:
        return []
    workers = max(1, min(int(workers), len(tasks)))
    if workers == 1:
        out = []
        for i, task in enumerate(tasks):
            res = _call(fn, task, deadline, must_start=(i == 0))
            if res is None:
                return None
            out.append(res)
        return out
    # spawn: çocuk süreç temiz başlar (fork + pyarrow iş parçacıkları kilitlenebilir).
    level = logging.getLogger().getEffectiveLevel()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(level,)) as ex:
        futures = [ex.submit(_call, fn, task, deadline, i < workers) for i, task in enumerate(tasks)]
        out = [f.result() for f in futures]
    return None if any(r is None for r in out) else out
