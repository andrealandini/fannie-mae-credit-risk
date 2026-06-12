"""PD model zoo — every model behind one interface.

PDModel subclasses wrap an sklearn-compatible pipeline:

  CohortModel        empirical default-rate lookup, FICO x LTV bands (baseline)
  LogisticPD         regularized logistic regression (guide's champion class)
  RandomForestPD     bagged trees challenger
  HistGBPD           sklearn histogram gradient boosting
  LightGBMPD         LightGBM challenger
  XGBoostPD          XGBoost challenger
  HazardLogitPD      discrete-time hazard logistic on the loan-year expansion
                     (adds age_year; produces the PD term structure)

All fit(X, y) on raw feature DataFrames (preprocessing is inside the
pipeline), return probabilities from predict_pd(X) (optionally isotonic-
calibrated via calibrate()), and persist via save()/load() (joblib).
Categorical features are ordinal-encoded for the tree models — uniform
across libraries and robust to unseen categories out-of-time.
"""

from abc import ABC, abstractmethod

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from dataset import CAT_FEATURES, NUM_FEATURES


def linear_preprocessor(num=NUM_FEATURES, cat=CAT_FEATURES):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001), cat),
    ])


def tree_preprocessor(num=NUM_FEATURES, cat=CAT_FEATURES):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=-1), cat),
    ])


class PDModel(ABC):
    name = "base"

    def __init__(self):
        self.pipe = self.build()
        self.calibrator = None

    @abstractmethod
    def build(self):
        ...

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def predict_pd(self, X):
        p = self.pipe.predict_proba(X)[:, 1]
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.clip(p, 1e-6, 1 - 1e-6)

    def calibrate(self, X_val, y_val):
        """Isotonic recalibration on held-out data (guide §3.2 step 6)."""
        raw = self.pipe.predict_proba(X_val)[:, 1]
        self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(
            raw, y_val)
        return self

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class CohortModel(PDModel):
    """Empirical default-rate table by credit-score x LTV band.

    The transparent baseline (guide model P1): no learning beyond cell
    means; every other model must beat it to justify its complexity.
    """

    name = "Cohort baseline"
    FICO_BINS = [0, 620, 660, 700, 740, 780, np.inf]
    LTV_BINS = [0, 60, 70, 80, 90, np.inf]

    def build(self):
        return None

    def _cells(self, X):
        f = pd.cut(X["borrower_credit_score"].fillna(-1), self.FICO_BINS)
        l = pd.cut(X["oltv"].fillna(-1), self.LTV_BINS)
        return f, l

    def fit(self, X, y):
        f, l = self._cells(X)
        df = pd.DataFrame({"f": f, "l": l, "y": np.asarray(y)})
        self.table = df.groupby(["f", "l"], observed=False)["y"].mean()
        self.base_rate = float(np.mean(y))
        return self

    def predict_pd(self, X):
        f, l = self._cells(X)
        p = self.table.reindex(pd.MultiIndex.from_arrays([f, l])).values
        return np.clip(np.where(np.isnan(p), self.base_rate, p),
                       1e-6, 1 - 1e-6)


class LogisticPD(PDModel):
    name = "Logistic regression"

    def build(self):
        return Pipeline([
            ("prep", linear_preprocessor()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
        ])

    def coefficients(self):
        prep = self.pipe.named_steps["prep"]
        clf = self.pipe.named_steps["clf"]
        return pd.Series(clf.coef_[0], index=prep.get_feature_names_out())


class RandomForestPD(PDModel):
    name = "Random forest"

    def build(self):
        return Pipeline([
            ("prep", tree_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=100, max_features="sqrt",
                n_jobs=-1, random_state=42)),
        ])


class HistGBPD(PDModel):
    name = "HistGradientBoosting"

    def build(self):
        return Pipeline([
            ("prep", tree_preprocessor()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
                min_samples_leaf=200, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.1,
                random_state=42)),
        ])


class LightGBMPD(PDModel):
    name = "LightGBM"

    def build(self):
        return Pipeline([
            ("prep", tree_preprocessor()),
            ("clf", LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=63,
                min_child_samples=200, reg_lambda=1.0, subsample=0.8,
                colsample_bytree=0.8, n_jobs=-1, random_state=42,
                verbosity=-1)),
        ])

    def importances(self):
        clf = self.pipe.named_steps["clf"]
        names = NUM_FEATURES + CAT_FEATURES
        imp = clf.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=names).sort_values(ascending=False)


class XGBoostPD(PDModel):
    name = "XGBoost"

    def build(self):
        return Pipeline([
            ("prep", tree_preprocessor()),
            ("clf", XGBClassifier(
                n_estimators=500, learning_rate=0.05, max_depth=6,
                min_child_weight=50, reg_lambda=1.0, subsample=0.8,
                colsample_bytree=0.8, tree_method="hist",
                n_jobs=-1, random_state=42, eval_metric="logloss")),
        ])


class HazardLogitPD(PDModel):
    """Discrete-time hazard logit (guide champion P2), annual periods.

    Fit on the loan-year expansion; age_year enters as dummies so the
    seasoning profile is unconstrained. predict_pd returns the per-period
    hazard; term_structure() converts hazards into cumulative PD curves.
    """

    name = "Discrete-time hazard logit"

    def build(self):
        return Pipeline([
            ("prep", linear_preprocessor(num=NUM_FEATURES,
                                         cat=CAT_FEATURES + ["age_year_cat"])),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
        ])

    @staticmethod
    def add_age(X, age_year):
        X = X.copy()
        X["age_year_cat"] = pd.Series(age_year, index=X.index).astype(str)
        return X

    def fit(self, panel, y):
        return super().fit(self.add_age(panel, panel["age_year"]), y)

    def predict_pd_rows(self, panel):
        """Per-period hazard for loan-year rows carrying their own age."""
        return super().predict_pd(self.add_age(panel, panel["age_year"]))

    def hazard(self, X, age_year):
        return super().predict_pd(self.add_age(X, np.full(len(X), age_year)))

    def term_structure(self, X, max_years=10):
        """Cumulative PD curve per loan: 1 - prod_y (1 - h_y)."""
        surv = np.ones(len(X))
        cum = np.empty((len(X), max_years))
        for yix in range(1, max_years + 1):
            h = self.hazard(X, yix)
            surv = surv * (1 - h)
            cum[:, yix - 1] = 1 - surv
        return cum

    def predict_pd(self, X, horizon_years=5):
        """Within-horizon cumulative PD — comparable to the cohort target."""
        return self.term_structure(X, max_years=horizon_years)[:, -1]
