"""Stage 2 (revision): validation-based model selection, multi-seed evaluation under two split
protocols, paired statistics and the destination-port ablation.

Parts (run all by default; each part writes its own outputs and can be rerun alone):
  select  For each protocol and task, every model gets the same budget: 4 settings
          (class weight x one parameter, config experiments.tuning_grid), trained on 80% of
          the training sample and scored on the remaining 20% (a random stratified split for the
          random protocol, the latest 20% of each (day, label) group for the temporal one).
          Score: binary F1, or macro-F1 over the well-represented families. The test set is
          not used.
  final   The selected setting of every model is retrained on the training sample of each seed
          and evaluated on the full test split of each protocol. Random protocol: the seed
          draws the split, the sample and the model randomness; temporal protocol: the split is
          fixed and the seed draws the sample and the model randomness. Resumable.
  stats   Seed-0 predictions: 1,000 paired bootstrap resamples (CIs and model differences) and
          exact McNemar tests.
  port    Random forest with the destination port kept (for de-duplication and as a feature).

Outputs in results/metrics: selection.csv, selected.json, runs.csv, stats_ci.csv,
stats_pairs.csv, port_ablation.csv, confusion_<protocol>_<task>_<model>.csv;
results/predictions/*.npz; models/<task>_<model>.joblib (random protocol, first seed) and
models/seeds/binary_rf_seed<s>.joblib (SHAP stability).
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_research import data as D
from ids_research import evaluate as E
from ids_research.benchmarks import model_tree_stats
from ids_research.config import get_logger, load_config, save_json
from ids_research.models import build_model

log = get_logger("experiments")
CFG = load_config()
P = CFG["paths"]
X_CFG = CFG["experiments"]
SEEDS = X_CFG["seeds"]
RARE = X_CFG["rare_families"]
FEATURES = json.load(open(P["processed_dir"] / "features.json"))["features"]
METRICS = P["results_dir"] / "metrics"
PRED_DIR = P["results_dir"] / "predictions"
PRED_DIR.mkdir(exist_ok=True)
(P["models_dir"] / "seeds").mkdir(exist_ok=True)


def base_params(model: str) -> dict:
    p = dict(CFG["models"][model])
    p.pop("class_weight", None)
    return p


def grid(model: str) -> list[dict]:
    g = X_CFG["tuning_grid"][model]
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def load_clean() -> pd.DataFrame:
    cols = FEATURES + D.META_COLS + [D.TIME_COL, "TemporalTest"]
    return pd.read_parquet(P["processed_dir"] / "clean.parquet", columns=cols)


def split(df: pd.DataFrame, protocol: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if protocol == "random":
        return D.split_train_test(df, CFG["data"]["test_size"], seed)
    if protocol == "temporal":
        m = df["TemporalTest"].to_numpy()
        return df.loc[~m].reset_index(drop=True), df.loc[m].reset_index(drop=True)
    raise ValueError(protocol)


def sample(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    ts = CFG["data"]["train_sample"]
    return D.stratified_sample(train, D.FAMILY_COL, ts["fraction"], ts["keep_all_below"], seed)


def keep_labels(task: str, y: np.ndarray) -> list | None:
    return None if task == "binary" else sorted(set(np.unique(y)) - set(RARE))


def val_score(task, y_true, y_pred) -> float:
    if task == "binary":
        return E.binary_metrics(y_true, y_pred)["f1"]
    return E.macro_f1_subset(y_true, y_pred, keep_labels(task, y_true))


# --------------------------------------------------------------------------- select
def part_select(df: pd.DataFrame) -> None:
    seed = SEEDS[0]
    rows = []
    for protocol in X_CFG["protocols"]:
        train, _ = split(df, protocol, seed)
        smp = sample(train, seed)
        del train
        if protocol == "random":
            itr, iva = train_test_split(np.arange(len(smp)), test_size=X_CFG["validation_size"],
                                        random_state=seed, stratify=smp[D.FAMILY_COL].to_numpy())
        else:
            vmask = D.temporal_split(smp, X_CFG["validation_size"])
            itr, iva = np.flatnonzero(~vmask), np.flatnonzero(vmask)
        Xtr, Xva = D.feature_matrix(smp.iloc[itr], FEATURES), D.feature_matrix(smp.iloc[iva], FEATURES)
        for task in X_CFG["tasks"]:
            ytr, yva = D.target_vector(smp.iloc[itr], task), D.target_vector(smp.iloc[iva], task)
            for model in X_CFG["models"]:
                for sid, setting in enumerate(grid(model)):
                    t0 = time.perf_counter()
                    clf = build_model(model, {**base_params(model), **setting}, n_jobs=-1, seed=seed)
                    clf.fit(Xtr, ytr)
                    s = val_score(task, yva, clf.predict(Xva))
                    rows.append({"protocol": protocol, "task": task, "model": model, "setting_id": sid,
                                 **{k: ("none" if v is None else v) for k, v in setting.items()},
                                 "val_score": s, "fit_s": time.perf_counter() - t0,
                                 "n_train": len(itr), "n_val": len(iva)})
                    log.info("select %s %s %s %s -> %.4f", protocol, task, model, setting, s)
                    pd.DataFrame(rows).to_csv(METRICS / "selection.csv", index=False)
        del smp, Xtr, Xva
        gc.collect()
    sel = pd.DataFrame(rows)
    chosen = {}
    for (protocol, task, model), g in sel.groupby(["protocol", "task", "model"]):
        best = g.loc[g["val_score"].idxmax()]
        chosen.setdefault(protocol, {}).setdefault(task, {})[model] = grid(model)[int(best["setting_id"])]
    save_json(chosen, METRICS / "selected.json")
    log.info("selected: %s", chosen)


# --------------------------------------------------------------------------- final
def part_final(df: pd.DataFrame) -> None:
    chosen = json.load(open(METRICS / "selected.json"))
    out = METRICS / "runs.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    have = set(zip(done.get("protocol", []), done.get("seed", []), done.get("task", []), done.get("model", [])))
    rows = done.to_dict("records")
    for protocol in X_CFG["protocols"]:
        for si, seed in enumerate(SEEDS):
            if all((protocol, seed, t, m) in have for t in X_CFG["tasks"] for m in X_CFG["models"]):
                continue
            train, test = split(df, protocol, seed)
            smp = sample(train, seed)
            del train
            gc.collect()
            Xtr, Xte = D.feature_matrix(smp, FEATURES), D.feature_matrix(test, FEATURES)
            for task in X_CFG["tasks"]:
                ytr, yte = D.target_vector(smp, task), D.target_vector(test, task)
                for model in X_CFG["models"]:
                    if (protocol, seed, task, model) in have:
                        continue
                    params = {**base_params(model), **chosen[protocol][task][model]}
                    clf = build_model(model, params, n_jobs=-1, seed=seed)
                    t0 = time.perf_counter()
                    clf.fit(Xtr, ytr)
                    train_s = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    pred = clf.predict(Xte)
                    pred_s = time.perf_counter() - t0
                    row = {"protocol": protocol, "seed": seed, "task": task, "model": model,
                           **{f"param_{k}": ("none" if v is None else v) for k, v in chosen[protocol][task][model].items()},
                           "train_rows": len(ytr), "test_rows": len(yte), "train_s": train_s,
                           "predict_flows_per_s": len(yte) / pred_s,
                           "in_memory_mb": model_tree_stats(clf).get("in_memory_mb", np.nan)}
                    score = None
                    if task == "binary":
                        score = clf.predict_proba(Xte)[:, 1]
                        row.update(E.binary_metrics(yte, pred, score))
                    else:
                        row.update(E.multiclass_metrics(yte, pred))
                        row["macro_f1_7"] = E.macro_f1_subset(yte, pred, keep_labels(task, yte))
                        row.update(E.rare_class_counts(yte, pred, RARE))
                        rep = E.per_class_report(yte, pred, sorted(np.unique(yte)))
                        for r in rep.itertuples():
                            row[f"f1_{r._1}"], row[f"prec_{r._1}"], row[f"rec_{r._1}"] = r.f1, r.precision, r.recall
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out, index=False)
                    log.info("final %s seed=%d %s %s: %s", protocol, seed, task, model,
                             {k: round(row[k], 4) for k in ("f1", "false_positive_rate", "macro_f1_7") if k in row})
                    if si == 0:
                        labels = [0, 1] if task == "binary" else sorted(np.unique(yte))
                        E.confusion_frame(yte, pred, labels).to_csv(
                            METRICS / f"confusion_{protocol}_{task}_{model}.csv")
                        np.savez_compressed(PRED_DIR / f"{protocol}_{task}_{model}.npz", y_true=yte, y_pred=pred,
                                            **({"score": score.astype(np.float32)} if score is not None else {}))
                        if protocol == "random":
                            joblib.dump(clf, P["models_dir"] / f"{task}_{model}.joblib", compress=3)
                    if protocol == "random" and task == "binary" and model == "rf":
                        joblib.dump(clf, P["models_dir"] / "seeds" / f"binary_rf_seed{seed}.joblib", compress=3)
                    del clf
                    gc.collect()
            del smp, test, Xtr, Xte
            gc.collect()


# --------------------------------------------------------------------------- stats
def part_stats() -> None:
    ci_rows, pair_rows = [], []
    for protocol in X_CFG["protocols"]:
        for task in X_CFG["tasks"]:
            preds, y_true = {}, None
            for model in X_CFG["models"]:
                z = np.load(PRED_DIR / f"{protocol}_{task}_{model}.npz", allow_pickle=True)
                y_true, preds[model] = z["y_true"], z["y_pred"]
            kl = keep_labels(task, y_true)
            pairs = [("hgb", "rf"), ("rf", "dtree"), ("hgb", "dtree"), ("rf", "logreg"), ("dtree", "logreg")]
            ci, diff = E.paired_bootstrap(y_true, preds, task, kl, X_CFG["bootstrap_resamples"], SEEDS[0], pairs)
            ci.insert(0, "task", task)
            ci.insert(0, "protocol", protocol)
            ci_rows.append(ci)
            for r in diff.to_dict("records"):
                r.update(E.mcnemar(y_true, preds[r["model_a"]], preds[r["model_b"]]))
                pair_rows.append({"protocol": protocol, "task": task, **r})
            log.info("stats %s %s done", protocol, task)
    pd.concat(ci_rows).to_csv(METRICS / "stats_ci.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(METRICS / "stats_pairs.csv", index=False)


# --------------------------------------------------------------------------- port ablation
def part_port() -> None:
    seed = SEEDS[0]
    chosen = json.load(open(METRICS / "selected.json"))["random"]
    port = "Destination Port"
    dfp = pd.read_parquet(P["processed_dir"] / "clean_port.parquet")
    rows = []
    train, test = D.split_train_test(dfp, CFG["data"]["test_size"], seed)
    del dfp
    smp = sample(train, seed)
    del train
    for feats, name in ((FEATURES + [port], "port_kept"), (FEATURES, "port_dedup_only")):
        Xtr, Xte = D.feature_matrix(smp, feats), D.feature_matrix(test, feats)
        for task in X_CFG["tasks"]:
            clf = build_model("rf", {**base_params("rf"), **chosen[task]["rf"]}, n_jobs=-1, seed=seed)
            ytr, yte = D.target_vector(smp, task), D.target_vector(test, task)
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            r = {"variant": name, "task": task, "rows_clean": len(smp), "test_rows": len(yte),
                 "test_portscan": int((test[D.FAMILY_COL] == "PortScan").sum())}
            if task == "binary":
                r.update(E.binary_metrics(yte, pred))
            else:
                r["macro_f1_7"] = E.macro_f1_subset(yte, pred, keep_labels(task, yte))
                r["f1_PortScan"] = float(E.per_class_report(yte, pred, ["PortScan"]).f1.iloc[0])
                if name == "port_kept":
                    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
                    r["port_importance_rank"] = int(list(imp.index).index(port) + 1)
            rows.append(r)
            log.info("port %s %s: %s", name, task, {k: v for k, v in r.items() if k in ("f1", "macro_f1_7")})
    pd.DataFrame(rows).to_csv(METRICS / "port_ablation.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["select", "final", "stats", "port"],
                    choices=["select", "final", "stats", "port"])
    args = ap.parse_args()
    df = load_clean() if {"select", "final"} & set(args.parts) else None
    if "select" in args.parts:
        part_select(df)
    if "final" in args.parts:
        part_final(df)
    del df
    gc.collect()
    if "stats" in args.parts:
        part_stats()
    if "port" in args.parts:
        part_port()


if __name__ == "__main__":
    main()
