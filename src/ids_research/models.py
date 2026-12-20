"""Model factory. All estimators are scikit-learn so that training, threading and
persistence are handled uniformly."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "dtree": "Decision Tree",
    "rf": "Random Forest",
    "hgb": "Hist. Gradient Boosting",
}

# Models whose training is parallelised internally and the mechanism used.
PARALLEL_MECHANISM = {
    "logreg": "none (lbfgs; BLAS threads only)",
    "dtree": "none (single-threaded)",
    "rf": "joblib threads, one tree per task",
    "hgb": "OpenMP threads over features/samples",
}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): compresses the heavy-tailed byte/time counters for linear models."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_model(name: str, params: dict[str, Any] | None = None, n_jobs: int = -1, seed: int = 42):
    p = dict(params or {})
    if name == "logreg":
        clf = LogisticRegression(
            max_iter=p.get("max_iter", 1000), C=p.get("C", 1.0),
            class_weight=p.get("class_weight"), random_state=seed,
        )
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("clf", clf),
        ])
    if name == "dtree":
        return DecisionTreeClassifier(class_weight=p.get("class_weight"),
                                      min_samples_leaf=p.get("min_samples_leaf", 1), random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=p.get("n_estimators", 100), class_weight=p.get("class_weight"),
            min_samples_leaf=p.get("min_samples_leaf", 1), n_jobs=n_jobs, random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=p.get("max_iter", 200), learning_rate=p.get("learning_rate", 0.1),
            l2_regularization=p.get("l2_regularization", 0.0), class_weight=p.get("class_weight"), early_stopping=True, random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def set_n_jobs(model, n_jobs: int) -> None:
    """Change the joblib parallelism of a fitted or unfitted model, where it has any."""
    est = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(est, "n_jobs"):
        est.set_params(n_jobs=n_jobs)


def final_estimator(model):
    return model[-1] if isinstance(model, Pipeline) else model
