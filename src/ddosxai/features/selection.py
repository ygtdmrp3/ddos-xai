"""Öznitelik seçimi (G2.7, K8).

Sıra raporla aynıdır ve her adım yalnız eğitim kümesinde öğrenilir:
  1. Eğitimde sabit kalan ve başka bir sütunun birebir kopyası olan sütunlar atılır.
  2. Kalanlar etiketle karşılıklı bilgiye (MI) göre sıralanır [10].
  3. Mutlak korelasyonu eşiği aşan çiftlerde MI'si düşük olan atılır [6].
  4. MI sırasında ilk `mi_keep` öznitelik bir ağaç modeline verilir; son sıra o
     modelin ortalama |SHAP| değeridir [25]. Sıranın tek bir modele bağlı kalmaması
     için model `shap_rounds` kez, eğitim kümesinin farklı tabakalı yarılarında eğitilir;
     her turun önemleri toplamı 1 olacak biçimde ölçeklenip ortalaması alınır ve her
     özniteliğin ilk k içinde kaç turda yer aldığı (kararlılık) da raporlanır.
k'nin seçimi doğrulama kümesine göre yapılır (bkz. studies.run_selection); test
kümesi bu adımların hiçbirinde kullanılmaz.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .basic import DropConstantDuplicate, nonfinite_to_nan

log = logging.getLogger(__name__)


def stratified_sample(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Sınıf oranlarını koruyan, sabit tohumlu alt örnek indeksleri (sıralı)."""
    y = np.asarray(y)
    if n >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    picks = []
    for cls in np.unique(y):
        pos = np.flatnonzero(y == cls)
        take = max(1, int(round(n * len(pos) / len(y))))
        picks.append(rng.choice(pos, size=min(take, len(pos)), replace=False))
    return np.sort(np.concatenate(picks))


def shap_matrix(model, X: np.ndarray) -> np.ndarray:
    """Ağaç modeli için (n, öznitelik) biçiminde 'saldırı' sınıfı SHAP değerleri."""
    import shap

    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # eski sürümler: sınıf başına liste
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, öznitelik, sınıf)
        values = values[:, :, -1]
    return values


def rank_features(X_train: pd.DataFrame, y_train: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Her özniteliğin elenme nedeni, MI değeri ve SHAP sırasını içeren tablo."""
    from ..models.zoo import make_pipeline

    sel, seed = cfg["selection"], int(cfg["seed"])
    pre = Pipeline([
        ("nonfinite", nonfinite_to_nan()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("filter", DropConstantDuplicate()),
    ]).fit(X_train)
    Xt = pre.transform(X_train)
    names = list(pre.get_feature_names_out(list(X_train.columns)))
    table = pd.DataFrame({"feature": list(X_train.columns)})
    table["status"] = np.where(table["feature"].isin(names), "", "sabit ya da kopya")

    idx = stratified_sample(y_train, int(sel["mi_sample"]), seed)
    mi = mutual_info_classif(Xt[idx], np.asarray(y_train)[idx], random_state=seed)
    mi_by_name = dict(zip(names, mi))
    table["mi"] = table["feature"].map(mi_by_name)

    corr = np.abs(np.corrcoef(Xt, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    threshold = float(sel["correlation_threshold"])
    kept: list[int] = []
    reason: dict[str, str] = {}
    for j in np.argsort(-mi, kind="stable"):
        partner = next((k for k in kept if corr[j, k] > threshold), None)
        if partner is None:
            kept.append(j)
        else:
            reason[names[j]] = f"korelasyon > {threshold:g}: {names[partner]}"
    mi_keep = int(sel["mi_keep"])
    for j in kept[mi_keep:]:
        reason[names[j]] = f"MI sırası > {mi_keep}"
    candidates = [names[j] for j in kept[:mi_keep]]
    table.loc[table["feature"].isin(list(reason)), "status"] = table["feature"].map(reason)
    log.info("SHAP sırası için %d aday (MI ve korelasyon sonrası)", len(candidates))

    rounds = int(sel.get("shap_rounds", 1))
    fraction = float(sel.get("shap_fit_fraction", 1.0))
    y_arr = np.asarray(y_train)
    importance = np.zeros((rounds, len(candidates)))
    for b in range(rounds):
        fit_idx = stratified_sample(y_arr, int(fraction * len(y_arr)), seed + 100 + b)
        model = make_pipeline(sel["shap_model"], cfg).fit(X_train.iloc[fit_idx][candidates], y_arr[fit_idx])
        sidx = stratified_sample(y_arr, int(sel["shap_sample"]), seed + 200 + b)
        Xs = model[:-1].transform(X_train.iloc[sidx][candidates])
        used = list(model[:-1].get_feature_names_out(candidates))
        by_name = dict(zip(used, np.abs(shap_matrix(model[-1], Xs)).mean(axis=0)))
        row = np.array([by_name.get(c, 0.0) for c in candidates])
        importance[b] = row / row.sum() if row.sum() > 0 else row
    table["shap_mean_abs"] = table["feature"].map(dict(zip(candidates, importance.mean(axis=0))))
    table["shap_std"] = table["feature"].map(dict(zip(candidates, importance.std(axis=0))))
    round_ranks = (-importance).argsort(axis=1).argsort(axis=1) + 1  # her turda 1 = en önemli
    for k in sel.get("k_values", []):
        table[f"top{k}_freq"] = table["feature"].map(dict(zip(candidates, (round_ranks <= int(k)).mean(axis=0))))
    table.loc[table["feature"].isin(candidates), "status"] = "aday"

    table["mi_rank"] = table["mi"].rank(ascending=False, method="first")
    table["shap_rank"] = table["shap_mean_abs"].rank(ascending=False, method="first")
    table = table.sort_values(["shap_rank", "mi_rank"], na_position="last").reset_index(drop=True)
    return table


def top_features(ranking: pd.DataFrame, k: int) -> list[str]:
    ranked = ranking.dropna(subset=["shap_rank"]).sort_values("shap_rank")
    if k > len(ranked):
        raise ValueError(f"k={k} ama yalnız {len(ranked)} aday var (selection.mi_keep'i artır)")
    return ranked["feature"].head(k).tolist()


def choose_k(curve: pd.DataFrame, model: str, candidates: list[int], max_loss: float) -> dict:
    """Doğrulama makro F1 kaybı tüm özniteliklere göre `max_loss`u aşmayan en küçük k."""
    rows = curve[curve["model"] == model].set_index("k")
    if "all" not in rows.index:
        raise ValueError(f"{model} için tüm öznitelikli sonuç yok")
    f1_all = float(rows.loc["all", "val_macro_f1"])
    for k in sorted(candidates):
        key = str(k)
        if key in rows.index and f1_all - float(rows.loc[key, "val_macro_f1"]) <= max_loss:
            return {"k": k, "val_macro_f1_all": f1_all, "val_macro_f1_k": float(rows.loc[key, "val_macro_f1"]),
                    "rule_met": True}
    k = max(candidates)
    return {"k": k, "val_macro_f1_all": f1_all, "val_macro_f1_k": float(rows.loc[str(k), "val_macro_f1"]),
            "rule_met": False}
