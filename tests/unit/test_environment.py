"""Ortam kaydı ve baştan çalıştırma: Docker'da alınan sonuçların başka ortamla karışmaması."""
from __future__ import annotations

import platform

import pytest
import yaml

from ddosxai import experiment
from ddosxai.cli import main

# Apple Silicon üzerindeki Docker'da /proc/cpuinfo böyle görünür: "model name" satırı yok.
ARM64_CPUINFO = "processor\t: 0\nBogoMIPS\t: 48.00\nFeatures\t: fp asimd\nCPU implementer\t: 0x61\n"


def _linux_cpuinfo(monkeypatch, tmp_path, text):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    path = tmp_path / "cpuinfo"
    path.write_text(text)
    return path


def test_cpu_model_in_arm64_container_uses_host_cpu(monkeypatch, tmp_path):
    cpuinfo = _linux_cpuinfo(monkeypatch, tmp_path, ARM64_CPUINFO)
    monkeypatch.setenv("DDOSXAI_HOST_CPU", "Apple M2")
    assert experiment._cpu_model(cpuinfo) == "Apple M2"


def test_cpu_model_without_any_name_reports_architecture(monkeypatch, tmp_path):
    cpuinfo = _linux_cpuinfo(monkeypatch, tmp_path, ARM64_CPUINFO)
    monkeypatch.setenv("DDOSXAI_HOST_CPU", "")  # docker compose değişkeni boş geçirebilir
    assert experiment._cpu_model(cpuinfo) == platform.machine()


def test_cpu_model_prefers_cpuinfo_model_name(monkeypatch, tmp_path):
    cpuinfo = _linux_cpuinfo(monkeypatch, tmp_path, "processor\t: 0\nmodel name\t: Intel(R) Xeon(R)\n")
    monkeypatch.setenv("DDOSXAI_HOST_CPU", "Apple M2")
    assert experiment._cpu_model(cpuinfo) == "Intel(R) Xeon(R)"


def _results_with_old_runs(root):
    for name in ("e01_baseline_lr_rf", "e07_shap", "_mac_yerel", "logs", "tests"):
        (root / name).mkdir(parents=True)
    (root / "e01_baseline_lr_rf" / "metrics.csv").write_text("model,split\nlr,test\n")
    return root


def test_archive_moves_only_experiment_folders_and_keeps_their_files(tmp_path):
    results = _results_with_old_runs(tmp_path / "results")
    dest = experiment.archive_results(results, stamp="20261201-120000")
    assert dest == results / "_onceki" / "20261201-120000"
    assert sorted(p.name for p in dest.iterdir()) == ["e01_baseline_lr_rf", "e07_shap"]
    assert (dest / "e01_baseline_lr_rf" / "metrics.csv").read_text() == "model,split\nlr,test\n"
    assert sorted(p.name for p in results.iterdir()) == ["_mac_yerel", "_onceki", "logs", "tests"]


def test_archive_without_experiment_folders_changes_nothing(tmp_path):
    (tmp_path / "logs").mkdir()
    assert experiment.archive_results(tmp_path) is None
    assert [p.name for p in tmp_path.iterdir()] == ["logs"]


def test_archive_never_merges_into_an_existing_archive(tmp_path):
    (tmp_path / "e01_baseline_lr_rf").mkdir()
    (tmp_path / "_onceki" / "20261201-120000").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        experiment.archive_results(tmp_path, stamp="20261201-120000")
    assert (tmp_path / "e01_baseline_lr_rf").is_dir()


def test_archive_command_uses_configured_results_folder(tmp_path):
    results = _results_with_old_runs(tmp_path / "results")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"base": str(experiment.C.DEFAULT_CONFIG),
                                        "paths": {"results_dir": str(results)}}))
    assert main(["archive", "--config", str(cfg_path)]) == 0
    archived = list((results / "_onceki").iterdir())
    assert len(archived) == 1
    assert sorted(p.name for p in archived[0].iterdir()) == ["e01_baseline_lr_rf", "e07_shap"]
