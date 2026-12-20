"""Stage 2a: select the L2 leaf regularisation of HistGradientBoosting on an inner validation
split of the training sample (the test set is not touched).

With the default (l2_regularization=0) the multiclass model diverges: leaf values of the tiny
classes (Heartbleed, Infiltration) explode once their predicted probabilities saturate, because
the Newton step divides by a hessian p(1-p) close to zero. Early stopping then halts after a few
iterations. Output: results/metrics/hgb_tuning.csv
"""
from __future__ import annotations

import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from ids_research import data as D
from ids_research.config import get_logger, load_config, load_json

log = get_logger("tune_hgb")
GRID = [
    {"learning_rate": 0.1, "l2_regularization": 0.0},
    {"learning_rate": 0.1, "l2_regularization": 1.0},
    {"learning_rate": 0.1, "l2_regularization": 10.0},
    {"learning_rate": 0.05, "l2_regularization": 1.0},
]


def main() -> None:
    cfg = load_config()
    P = cfg["paths"]
    feats = load_json(P["processed_dir"] / "features.json")["features"]
    tr = pd.read_parquet(P["processed_dir"] / "train_sample.parquet")
    X, y = D.feature_matrix(tr, feats), D.target_vector(tr, "multiclass")
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=cfg["seed"])
    rows = []
    for params in GRID:
        m = HistGradientBoostingClassifier(max_iter=cfg["models"]["hgb"]["max_iter"], early_stopping=True,
                                           random_state=cfg["seed"], **params)
        t = time.perf_counter()
        m.fit(Xa, ya)
        row = {**params, "iterations": m.n_iter_, "final_val_neg_logloss": float(m.validation_score_[-1]),
               "inner_val_macro_f1": f1_score(yb, m.predict(Xb), average="macro"),
               "fit_s": time.perf_counter() - t}
        rows.append(row)
        log.info("%s", row)
    df = pd.DataFrame(rows)
    df.to_csv(P["results_dir"] / "metrics" / "hgb_tuning.csv", index=False)
    best = df.loc[df.inner_val_macro_f1.idxmax()]
    log.info("Best on inner validation: lr=%s l2=%s", best.learning_rate, best.l2_regularization)


if __name__ == "__main__":
    main()
