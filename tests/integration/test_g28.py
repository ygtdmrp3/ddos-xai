"""G2.8 sentetik veride: literatür yeniden üretimleri ([6], [9], [10]) ve çalışma noktası."""
import json

from ddosxai import config as C
from ddosxai.literature import run_literature, run_operating_point

SYNTH_CLASSES = ["Benign", "DNS", "LDAP"]  # sentetik eğitim gününde bulunan DrDoS türleri


def _cfg(env, file_name, **overrides):
    return C.load_config(C.REPO_ROOT / "experiments" / "part2" / file_name,
                         overrides={**env["overrides"], **overrides})


def _features(cfg):
    return json.loads((C.results_dir(cfg) / cfg["name"] / "features.json").read_text())


def test_aslan_conditions_differ_only_in_split_and_ports(pipeline_env):
    cfg = _cfg(pipeline_env, "e08_lit_aslan.yaml", models=["j48", "nb"])
    for cond in cfg["conditions"]:
        if cond["split"] == "random":
            cond.update(classes=SYNTH_CLASSES, per_class=60, repeats=2)
    table = run_literature(cfg)
    assert sorted(table["condition"].unique()) == sorted(c["name"] for c in cfg["conditions"])
    assert len(table) == 2 * len(cfg["conditions"]) and table["macro_f1"].between(0, 1).all()
    assert (table.loc[table["split"] == "random", "n_test"] == 54).all()  # 3 sınıf × 60 akış × %30
    feats = _features(cfg)
    for cond in cfg["conditions"]:
        assert ("Destination Port" in feats[cond["name"]]) == bool(cond.get("identifiers"))
        assert len(feats[cond["name"]]) == (20 if cond.get("identifiers") else 18)
    assert len(run_literature(cfg)) == len(table)  # biten satırlar yeniden hesaplanmaz


def test_kayacan_mi_conditions_use_ten_features(pipeline_env):
    cfg = _cfg(pipeline_env, "e09_lit_kayacan.yaml", models=["knn", "nb"])
    table = run_literature(cfg)
    feats = _features(cfg)
    assert all(len(feats[c["name"]]) == 10 for c in cfg["conditions"] if c.get("mi_top"))
    assert set(table["model"]) == {"knn", "nb"} and table["tnr"].between(0, 1).all()


def test_golchin_efs_sets_are_nested_and_portmap_is_reported(pipeline_env):
    cfg = _cfg(pipeline_env, "e10_lit_golchin.yaml", models=["lr", "nb"], efs={"sample": 1500, "rf_trees": 30})
    table = run_literature(cfg)
    feats = _features(cfg)
    assert set(feats["efs_5"]) <= set(feats["efs_10"]) <= set(feats["efs_20"])
    assert len(feats["tum_oznitelikler"]) > len(feats["efs_20"])
    assert table["portmap_attack_recall"].notna().all()


def test_operating_point_thresholds_respect_validation_targets(pipeline_env):
    cfg = _cfg(pipeline_env, "e11_operating_point.yaml")
    cfg["features"] = {}          # sentetik veride seçim dosyası yok: bütün öznitelikler
    cfg["shap"] = {"model": "dt"}
    cfg["operating_point"]["resampling"] = ["none", "adasyn", "agirlik"]
    table = run_operating_point(cfg)
    assert set(table["variant"]) == {"none", "adasyn", "agirlik"}
    tuned = table[table["val_fpr_target"].notna()]
    assert len(tuned) == 3 * len(cfg["operating_point"]["val_fpr_targets"])
    assert (tuned["val_fpr"] <= tuned["val_fpr_target"] + 1e-12).all()
