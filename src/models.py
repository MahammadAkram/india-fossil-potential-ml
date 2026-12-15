"""
Model factories shared by NB07 (MaxEnt), NB08 (RF / LightGBM), NB09 (validation) and NB11 (maps).

Each make_* function returns a *function* that builds a fresh, unfitted model, which is what
`src.utils.spatial_cv` expects. Keep all model settings here so every notebook uses the same ones.
"""

import os

import elapid
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.utils import SEED

N_JOBS = os.cpu_count() or 4


def make_maxent(beta=1.0, seed=SEED):
    """MaxEnt with linear + quadratic + hinge features, cloglog output."""
    return lambda: elapid.MaxentModel(feature_types=["linear", "quadratic", "hinge"],
                                      beta_multiplier=beta, transform="cloglog",
                                      n_cpus=N_JOBS, random_state=seed)


def make_rf(cat, cat_values, max_features="sqrt", min_samples_leaf=1, seed=SEED):
    """Random Forest; categorical columns `cat` are one-hot encoded with fixed `cat_values`."""
    def build():
        onehot = ColumnTransformer(
            [("litho", OneHotEncoder(categories=[cat_values] * len(cat), handle_unknown="ignore"), cat)],
            remainder="passthrough")
        rf = RandomForestClassifier(n_estimators=500, max_features=max_features,
                                    min_samples_leaf=min_samples_leaf,
                                    class_weight="balanced_subsample",
                                    n_jobs=N_JOBS, random_state=seed)
        return Pipeline([("prep", onehot), ("rf", rf)])
    return build


def make_lgbm(num_leaves=15, n_estimators=300, min_child_samples=20, learning_rate=0.05, seed=SEED):
    """LightGBM gradient-boosted trees (categorical handled natively via fit kwargs)."""
    return lambda: lgb.LGBMClassifier(
        num_leaves=num_leaves, n_estimators=n_estimators, learning_rate=learning_rate,
        min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, is_unbalance=True,
        n_jobs=N_JOBS, random_state=seed, verbose=-1)


def maxent_fit_kw(features, cat):
    """elapid wants the *indices* of categorical columns."""
    return {"categorical": [features.index(c) for c in cat if c in features]}


def lgbm_fit_kw(cat):
    return {"categorical_feature": list(cat)}
