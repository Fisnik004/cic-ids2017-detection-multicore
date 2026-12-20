"""SHAP explanations for tree models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .models import final_estimator


def tree_explainer(model):
    return shap.TreeExplainer(final_estimator(model))


def shap_values_3d(explainer, X: np.ndarray) -> np.ndarray:
    """SHAP values as an array of shape (n_samples, n_features, n_outputs)."""
    vals = explainer.shap_values(X, check_additivity=False)
    if isinstance(vals, list):                      # older shap: list per class
        vals = np.stack(vals, axis=-1)
    vals = np.asarray(vals)
    if vals.ndim == 2:
        vals = vals[:, :, None]
    return vals


def global_importance(shap3: np.ndarray, features: list[str], classes: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature and output class, plus the mean over classes."""
    mean_abs = np.abs(shap3).mean(axis=0)            # (features, outputs)
    df = pd.DataFrame(mean_abs, index=features, columns=[str(c) for c in classes])
    df["mean_over_classes"] = df.mean(axis=1)
    return df.sort_values("mean_over_classes", ascending=False)


def local_explanation(explainer, x: np.ndarray, features: list[str], class_index: int) -> pd.DataFrame:
    """Per-feature SHAP contributions for a single flow and one output class."""
    vals = shap_values_3d(explainer, x.reshape(1, -1))[0, :, class_index]
    base = np.atleast_1d(explainer.expected_value)[class_index]
    df = pd.DataFrame({"feature": features, "value": x.ravel(), "shap": vals})
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    df.attrs["base_value"] = float(base)
    return df
