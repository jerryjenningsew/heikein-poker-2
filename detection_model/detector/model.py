from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier

MODEL_NAME = "pdx-gbr"
MODEL_VERSION = "1.0.0"
FRAMEWORK = "gradient-boosted-trees"
BOUNDARY = "exact"
BATCH_TOP_FRACTION = 0.1
USE_TEMPORAL = False
SEED = 1301
PER_LABEL = 260


def build_and_fit(x: np.ndarray, y: np.ndarray, *, seed: int = SEED):
    positive = max(int(np.sum(y == 1)), 1)
    negative = max(int(np.sum(y == 0)), 1)
    estimator = XGBClassifier(
        n_estimators=600,
        learning_rate=0.028,
        max_depth=6,
        min_child_weight=3.0,
        subsample=0.85,
        colsample_bytree=0.7,
        reg_lambda=2.5,
        reg_alpha=0.5,
        gamma=0.5,
        scale_pos_weight=negative / positive,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    estimator.fit(x, y)
    return estimator


def raw_scores(estimator, x: np.ndarray) -> np.ndarray:
    return np.asarray(estimator.predict_proba(x)[:, 1], dtype=float)
