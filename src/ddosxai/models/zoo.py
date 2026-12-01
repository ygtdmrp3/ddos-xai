"""Part 1 makalesindeki altı model, literatür modelleri ve ortak ön işleme hattı (4.4).

xgboost ve lightgbm yalnız kullanıldıklarında içe aktarılır; macOS'ta libomp
eksikse LR/RF deneyleri yine çalışır. Literatür modelleri (G2.8) yeniden üretilen
çalışmaların karşılıklarıdır: [9]'daki Weka modelleri (J48, karar kütüğü, KNN,
AdaBoostM1, BayesNet yerine Gaussian NB), [10]'daki KNN ve NB, [6]'daki doğrusal SVM.
"""
from __future__ import annotations

from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as SamplerPipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ..features.basic import DropConstantDuplicate, nonfinite_to_nan

MODEL_NAMES = ("lr", "dt", "rf", "xgb", "lgbm", "mlp", "knn", "nb", "ds", "j48", "ada", "svm")


class AdasynOrSmote(ADASYN):
    """ADASYN; azınlık örneklerinin hiçbir komşusu çoğunluk sınıfından değilse SMOTE.

    ADASYN bu durumda örnek üretemez (imbalanced-learn de SMOTE'u önerir). Hangisinin
    kullanıldığı `used_` niteliğinde kalır ve sonuç tablosuna yazılır.
    """

    def _fit_resample(self, X, y):
        try:
            out = super()._fit_resample(X, y)
            self.used_ = "adasyn"
            return out
        except RuntimeError:
            self.used_ = "smote"
            return SMOTE(random_state=self.random_state).fit_resample(X, y)


def make_estimator(name: str, seed: int, params: dict | None = None, class_weight=None):
    p = dict(params or {})
    if name == "lr":
        return LogisticRegression(**{"max_iter": 2000, "class_weight": class_weight, **p})
    if name == "dt":
        return DecisionTreeClassifier(**{"random_state": seed, "class_weight": class_weight, **p})
    if name == "rf":
        return RandomForestClassifier(**{"n_estimators": 100, "n_jobs": -1, "random_state": seed,
                                         "class_weight": class_weight, **p})
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**{"n_estimators": 300, "max_depth": 8, "learning_rate": 0.1,
                                "tree_method": "hist", "n_jobs": -1, "random_state": seed,
                                "eval_metric": "logloss", **p})
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        # min_child_weight=1 (XGBoost'un varsayılanı): LightGBM'in 1e-3 varsayılanıyla çok sınıflı
        # eğitimde Hessian'ı çok küçük yapraklar dev adımlar üretip kaybı ıraksatıyordu
        # (gerçek veride eğitim makro F1 0,12; bu ayarla 0,67).
        return LGBMClassifier(**{"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 63,
                                 "min_child_weight": 1.0, "random_state": seed, "n_jobs": -1,
                                 "verbose": -1, "class_weight": class_weight, **p})
    if name == "mlp":
        return MLPClassifier(**{"hidden_layer_sizes": (64, 32), "early_stopping": True,
                                "max_iter": 200, "random_state": seed, **p})
    if name == "knn":
        return KNeighborsClassifier(**{"n_neighbors": 5, "n_jobs": -1, **p})
    if name == "nb":
        return GaussianNB(**p)
    if name == "ds":  # karar kütüğü: tek bölünmeli ağaç (Weka DecisionStump)
        return DecisionTreeClassifier(**{"max_depth": 1, "criterion": "entropy", "random_state": seed, **p})
    if name == "j48":  # C4.5'e en yakın sklearn ağacı: entropi, yaprakta en az 2 örnek (Weka varsayılanı)
        return DecisionTreeClassifier(**{"criterion": "entropy", "min_samples_leaf": 2, "random_state": seed,
                                         "class_weight": class_weight, **p})
    if name == "ada":  # Weka AdaBoostM1 varsayılanı: 10 tur, karar kütüğü
        return AdaBoostClassifier(**{"estimator": DecisionTreeClassifier(max_depth=1), "n_estimators": 10,
                                     "random_state": seed, **p})
    if name == "svm":
        return LinearSVC(**{"C": 1.0, "max_iter": 5000, "random_state": seed, "class_weight": class_weight, **p})
    raise ValueError(f"Bilinmeyen model: {name} (seçenekler: {', '.join(MODEL_NAMES)})")


def make_pipeline(name: str, cfg: dict, params: dict | None = None) -> Pipeline:
    """NaN/Inf → medyan → sabit/kopya sütun eleme → (ölçekleme) → (ADASYN) → model.

    Ölçekleme varsayılan olarak z-skor, `preprocessing.scaler: minmax` ile [0, 1] aralığıdır.
    ADASYN yalnız `fit` sırasında, yalnız eğitim kümesine uygulanır (doğrulama ve test olduğu gibi kalır).
    """
    pre, seed = cfg["preprocessing"], int(cfg["seed"])
    resampling = pre.get("resampling")
    class_weight = "balanced" if resampling == "class_weight" else None
    steps = [
        ("nonfinite", nonfinite_to_nan()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("filter", DropConstantDuplicate()),
    ]
    if name in pre.get("scale_models", []):
        steps.append(("scale", MinMaxScaler() if pre.get("scaler") == "minmax" else StandardScaler()))
    model = ("model", make_estimator(name, seed, params, class_weight))
    if resampling == "adasyn":
        return SamplerPipeline([*steps, ("resample", AdasynOrSmote(random_state=seed)), model])
    return Pipeline([*steps, model])
