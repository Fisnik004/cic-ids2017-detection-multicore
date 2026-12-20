"""Stage 2: train and evaluate classifiers (binary and multiclass), class-imbalance ablation
and a learning curve.

Usage: python scripts/02_train_evaluate.py [--part main ablation curve]
"""
from __future__ import annotations

import argparse
import gc
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ids_research import data as D
from ids_research import evaluate as E
from ids_research.config import get_logger, load_config, load_json, save_json, set_seed
from ids_research.models import MODEL_NAMES, build_model
from ids_research.profiling import measure

log = get_logger("train_evaluate")


def load_split(cfg):
    P = cfg["paths"]["processed_dir"]
    features = load_json(P / "features.json")["features"]
    train = pd.read_parquet(P / "train_sample.parquet")
    test = pd.read_parquet(P / "test.parquet")
    return features, train, test


def fit_and_score(name, params, task, X_tr, y_tr, X_te, y_te, classes, seed, n_boot, model_path=None):
    """Fit one model, time training and test-set inference, and compute all metrics."""
    model = build_model(name, params, n_jobs=-1, seed=seed)
    with measure() as m_fit:
        model.fit(X_tr, y_tr)
    with measure() as m_pred:
        if task == "binary":
            score = model.predict_proba(X_te)[:, 1]
            pred = (score >= 0.5).astype(np.int8)
        else:
            pred = model.predict(X_te)
            score = None
    row = {"task": task, "model": name, "model_name": MODEL_NAMES[name],
           "class_weight": params.get("class_weight") or "none", "train_rows": len(y_tr), "test_rows": len(y_te),
           "train_s": m_fit.result.wall_s, "train_cpu_s": m_fit.result.cpu_total_s,
           "train_parallelism": m_fit.result.effective_parallelism, "train_rss_peak_mb": m_fit.result.rss_peak_mb,
           "train_rss_delta_mb": m_fit.result.rss_delta_peak_mb,
           "predict_s": m_pred.result.wall_s, "predict_throughput_rows_s": len(y_te) / m_pred.result.wall_s}
    if task == "binary":
        met = E.binary_metrics(y_te, pred, score)
        lo, hi = E.bootstrap_ci(y_te, pred, lambda a, b: E.f1_score(a, b, zero_division=0), n_boot, seed)
        row.update(met)
        row.update({"f1_ci_low": lo, "f1_ci_high": hi})
        per_class = E.per_class_report(y_te, pred, [0, 1]).replace({"class": {0: "Benign", 1: "Attack"}})
        cm = E.confusion_frame(y_te, pred, [0, 1])
        cm.index = cm.columns = ["Benign", "Attack"]
    else:
        met = E.multiclass_metrics(y_te, pred)
        enc = LabelEncoder().fit(classes)
        lo, hi = E.bootstrap_ci(enc.transform(y_te), enc.transform(pred), E.macro_f1, n_boot, seed)
        row.update(met)
        row.update({"macro_f1_ci_low": lo, "macro_f1_ci_high": hi})
        per_class = E.per_class_report(y_te, pred, classes)
        cm = E.confusion_frame(y_te, pred, classes)
    if model_path is not None:
        joblib.dump(model, model_path, compress=3)
        row["model_size_mb"] = os.path.getsize(model_path) / 2**20
    return model, row, per_class, cm


def class_order(test: pd.DataFrame) -> list[str]:
    return test[D.FAMILY_COL].astype(str).value_counts().index.tolist()


def run_main(cfg, features, train, test, only=None):
    P = cfg["paths"]
    seed, n_boot = cfg["seed"], cfg["experiments"]["bootstrap_resamples"]
    X_tr, X_te = D.feature_matrix(train, features), D.feature_matrix(test, features)
    classes = class_order(test)
    out_csv = P["results_dir"] / "metrics" / "model_results.csv"
    models = only or cfg["experiments"]["models"]
    # When re-running a subset of models, keep the stored rows of the others.
    rows = []
    if only and out_csv.exists():
        rows = pd.read_csv(out_csv).query("model not in @models").to_dict("records")
    for task in cfg["experiments"]["tasks"]:
        y_tr, y_te = D.target_vector(train, task), D.target_vector(test, task)
        for name in models:
            t = time.perf_counter()
            log.info("Training %s / %s on %d rows", task, name, len(y_tr))
            model, row, per_class, cm = fit_and_score(
                name, cfg["models"][name], task, X_tr, y_tr, X_te, y_te, classes, seed, n_boot,
                P["models_dir"] / f"{task}_{name}.joblib")
            rows.append(row)
            per_class.to_csv(P["results_dir"] / "metrics" / f"per_class_{task}_{name}.csv", index=False)
            cm.to_csv(P["results_dir"] / "metrics" / f"confusion_{task}_{name}.csv")
            key = "f1" if task == "binary" else "macro_f1"
            log.info("  %s=%.4f train=%.1fs predict=%.2fs (total %.0fs)", key, row[key], row["train_s"],
                     row["predict_s"], time.perf_counter() - t)
            order = {m: i for i, m in enumerate(cfg["experiments"]["models"])}
            pd.DataFrame(rows).sort_values(["task", "model"], key=lambda c: c.map(order) if c.name == "model" else c
                                           ).to_csv(out_csv, index=False)
            del model
            gc.collect()


def run_ablation(cfg, features, train, test):
    """Effect of class weighting on minority-class recall (multiclass task)."""
    P = cfg["paths"]
    seed, n_boot = cfg["seed"], cfg["experiments"]["bootstrap_resamples"]
    X_tr, X_te = D.feature_matrix(train, features), D.feature_matrix(test, features)
    y_tr, y_te = D.target_vector(train, "multiclass"), D.target_vector(test, "multiclass")
    classes = class_order(test)
    rows, recalls = [], []
    ab = cfg["experiments"]["imbalance_ablation"]
    for name in ab["models"]:
        for cw in ab["class_weights"]:
            params = dict(cfg["models"][name], class_weight=cw)
            log.info("Ablation %s class_weight=%s", name, cw)
            _, row, per_class, _ = fit_and_score(name, params, "multiclass", X_tr, y_tr, X_te, y_te,
                                                 classes, seed, n_boot)
            rows.append(row)
            per_class["model"], per_class["class_weight"] = name, cw or "none"
            recalls.append(per_class)
            pd.DataFrame(rows).to_csv(P["results_dir"] / "metrics" / "imbalance_ablation.csv", index=False)
            pd.concat(recalls).to_csv(P["results_dir"] / "metrics" / "imbalance_ablation_per_class.csv", index=False)
            gc.collect()


def run_curve(cfg, features, test):
    """Learning curve: test performance and training cost versus training-set size."""
    P = cfg["paths"]
    seed = cfg["seed"]
    lc = cfg["experiments"]["learning_curve"]
    full_train = pd.read_parquet(P["processed_dir"] / "train.parquet")
    X_te, y_te = D.feature_matrix(test, features), D.target_vector(test, "multiclass")
    rows = []
    for n in lc["sizes"]:
        sub = D.stratified_subset(full_train, D.FAMILY_COL, n, seed)
        X, y = D.feature_matrix(sub, features), D.target_vector(sub, "multiclass")
        model = build_model(lc["model"], cfg["models"][lc["model"]], n_jobs=lc["n_jobs"], seed=seed)
        with measure() as m:
            model.fit(X, y)
        t = time.perf_counter()
        pred = model.predict(X_te)
        pred_s = time.perf_counter() - t
        met = E.multiclass_metrics(y_te, pred)
        rows.append({"train_rows": len(y), "train_s": m.result.wall_s, "train_cpu_s": m.result.cpu_total_s,
                     "train_rss_peak_mb": m.result.rss_peak_mb, "predict_s": pred_s, **met})
        log.info("Curve n=%d macro_f1=%.4f train=%.1fs", len(y), met["macro_f1"], m.result.wall_s)
        pd.DataFrame(rows).to_csv(P["results_dir"] / "metrics" / "learning_curve.csv", index=False)
        del model, X, sub
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["main", "ablation", "curve"])
    ap.add_argument("--models", nargs="+", help="re-run only these models in the main part")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    features, train, test = load_split(cfg)
    log.info("Training sample %d rows, test %d rows, %d features", len(train), len(test), len(features))
    if "main" in args.part:
        run_main(cfg, features, train, test, args.models)
    if "ablation" in args.part:
        run_ablation(cfg, features, train, test)
    if "curve" in args.part:
        del train
        gc.collect()
        run_curve(cfg, features, test)
    save_json({"parts": args.part, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
              cfg["paths"]["results_dir"] / "metrics" / "train_evaluate_status.json")


if __name__ == "__main__":
    main()
