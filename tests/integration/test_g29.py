"""G2.9 sentetik veride: karar → SHAP gerekçesi → kural metni ve engelleme benzetimi."""
import json

import pandas as pd

from ddosxai import config as C
from ddosxai.rules import run_rules


def test_rules_pipeline_writes_unexecuted_rule_text_policies_and_audit_log(pipeline_env):
    cfg = C.load_config(C.REPO_ROOT / "experiments" / "part2" / "e12_rules.yaml", overrides=pipeline_env["overrides"])
    cfg["features"] = {}           # sentetik veride seçim dosyası yok: bütün öznitelikler
    cfg["shap"] = {"model": "dt"}
    summary = run_rules(cfg)
    out = C.results_dir(cfg) / cfg["name"]
    text = (out / "rules.txt").read_text()
    assert text.splitlines()[0].startswith("#") and "ÇALIŞTIRILMAZ" in text.splitlines()[0]
    policies = pd.read_csv(out / "policies.csv")
    assert len(policies) == len(cfg["rules"]["policies"])
    assert policies[["attack_blocked_share", "benign_blocked_share"]].stack().between(0, 1).all()
    lines = (out / "decisions_sample.jsonl").read_text().splitlines()
    assert lines and all(len(json.loads(x)["top3"]) <= 3 for x in lines)
    assert {"n_flows", "n_flagged", "reflection_key_share", "rule_ms_median"} <= set(summary)
