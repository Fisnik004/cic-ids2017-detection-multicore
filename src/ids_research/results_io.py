"""Read experiment outputs (used by the figure script, the dashboard and the report builder)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, load_json

RESULTS = PROJECT_ROOT / "results"

# Categorical palette, fixed order (validated reference palette, light mode).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = {"logreg": PALETTE[0], "dtree": PALETTE[1], "rf": PALETTE[2], "hgb": PALETTE[3]}
MODEL_MARKERS = {"logreg": "o", "dtree": "s", "rf": "^", "hgb": "D"}
MODEL_LABELS = {"logreg": "Logistic Regression", "dtree": "Decision Tree", "rf": "Random Forest",
                "hgb": "Hist. Gradient Boosting"}
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def csv(rel: str) -> pd.DataFrame | None:
    p = RESULTS / rel
    return pd.read_csv(p) if p.exists() else None


def js(rel: str):
    p = RESULTS / rel
    return load_json(p) if p.exists() else None


def exists(rel: str) -> bool:
    return (RESULTS / rel).exists()


def path(rel: str) -> Path:
    return RESULTS / rel
