"""Model-building code shared by the modeling notebook."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import features as F

SEED = 42
TRAIN_SAMPLE = 300_000   # training requests used to fit the models
VALID_SAMPLE = 100_000   # validation requests used to tune them


def make_preprocessor():
    """Categories -> 0/1 columns (values seen fewer than 50 times are pooled as
    "infrequent"). Flags pass through. Workload counts are rescaled."""
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
         F.CATEGORICAL_FEATURES),
        ("passthrough", F.FLAG_FEATURES),
        (StandardScaler(), F.NUMERIC_FEATURES),
    )


def make_pipeline(model):
    """Preprocessing followed by a model."""
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def make_model(kind, settings):
    """One of the model types with the given settings."""
    if kind == "Logistic regression":
        return make_pipeline(LogisticRegression(max_iter=2000, **settings))
    if kind == "Decision tree":
        return make_pipeline(DecisionTreeClassifier(random_state=SEED, **settings))
    if kind == "Random forest":
        return make_pipeline(RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                    random_state=SEED, **settings))
    if kind == "XGBoost":
        return make_pipeline(XGBClassifier(learning_rate=0.1, subsample=0.8,
                                           colsample_bytree=0.8, eval_metric="logloss",
                                           n_jobs=-1, random_state=SEED, **settings))
    raise ValueError(f"unknown model type: {kind}")


class GroupRate:
    """A lookup table: predict the share of training requests with the same
    values of `keys` that closed within 24 hours. Groups with fewer than
    `min_count` training requests, or not seen in training, get the overall rate.

    With keys = complaint type and descriptor, this is the "what is the
    complaint?" reference that every real model has to beat.
    """

    def __init__(self, keys, min_count=50):
        self.keys = keys
        self.min_count = min_count

    def fit(self, X, y):
        self.overall_ = float(np.mean(y))
        if not self.keys:   # no keys: the overall rate for everyone (the baseline)
            self.rates_ = None
            return self
        stats = pd.DataFrame({"y": np.asarray(y)}, index=pd.MultiIndex.from_frame(X[self.keys]))
        grouped = stats.groupby(level=list(range(len(self.keys))), observed=True)["y"].agg(["mean", "size"])
        self.rates_ = grouped.loc[grouped["size"] >= self.min_count, "mean"]
        return self

    def predict_proba(self, X):
        if self.rates_ is None:
            p = np.full(len(X), self.overall_)
        else:
            index = pd.MultiIndex.from_frame(X[self.keys].astype(str))
            rates = self.rates_.copy()
            rates.index = rates.index.map(lambda key: tuple(str(k) for k in key))
            p = rates.reindex(index).to_numpy(dtype=float)
            p = np.where(np.isnan(p), self.overall_, p)
        p = np.clip(p, 0.001, 0.999)   # keep log loss finite for groups at 0% or 100%
        return np.column_stack([1 - p, p])


def sample_period(df, name, n, seed=SEED):
    """A random sample of `n` requests from one period ('train', 'valid'), or the
    whole period if n is None."""
    rows = df[F.period(df) == name]
    return rows if n is None or n >= len(rows) else rows.sample(n, random_state=seed)
