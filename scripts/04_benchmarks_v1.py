"""Stage 4: computer-architecture benchmarks on this machine.

Usage: python scripts/04_benchmarks.py [--part storage ingestion training batch parallel]
Run with no other heavy programs open; results/benchmarks/*.csv hold every repeat.
"""
from __future__ import annotations

import argparse
import gc
import shutil
import time

import joblib
import numpy as np
import pandas as pd

from ids_research import benchmarks as B
from ids_research import data as D
from ids_research.config import get_logger, load_config, load_json, save_json, set_seed
from ids_research.profiling import system_info

log = get_logger("benchmarks")
ALL_PARTS = ["storage", "ingestion", "training", "batch", "parallel", "shap"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=ALL_PARTS)
    args = ap.parse_args()
    cfg = load_config()
    P = cfg["paths"]
    bc = cfg["benchmarks"]
    seed = cfg["seed"]
    set_seed(seed)
    out = P["results_dir"] / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    save_json(system_info(), out / "system_info_benchmarks.json")
    features = load_json(P["processed_dir"] / "features.json")["features"]
    raw_files = D.list_raw_files(P["raw_dir"])
    work = P["interim_dir"] / "bench"

    if "storage" in args.part:
        log.info("Storage benchmark")
        table = pd.concat([pd.read_parquet(P["processed_dir"] / "train.parquet"),
                           pd.read_parquet(P["processed_dir"] / "test.parquet")], ignore_index=True)
        projection = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                      "Flow Bytes/s", "Packet Length Mean", D.FAMILY_COL]
        df = B.bench_storage(table, raw_files, work, bc["repeats"], projection)
        df.to_csv(out / "storage.csv", index=False)
        B.bench_dtype_memory(table, features).to_csv(out / "dtype_memory.csv", index=False)
        del table
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)   # 1 GB of temporary copies; sizes are recorded

    if "ingestion" in args.part:
        log.info("Parallel ingestion benchmark")
        runs, tasks = B.bench_ingestion(raw_files, work / "partitioned", bc["ingestion_workers"],
                                        bc["repeats"], cfg["data"]["drop_features"])
        runs.to_csv(out / "ingestion_runs.csv", index=False)
        tasks.to_csv(out / "ingestion_tasks.csv", index=False)
        B.add_speedup(runs, "workload").to_csv(out / "ingestion_scaling.csv", index=False)
        shutil.rmtree(work, ignore_errors=True)

    if "training" in args.part:
        log.info("Training scaling benchmark")
        train = pd.read_parquet(P["processed_dir"] / "train_sample.parquet")
        wl = D.stratified_subset(train, D.FAMILY_COL, bc["workload_rows"], seed)
        X, y = D.feature_matrix(wl, features), D.target_vector(wl, "multiclass")
        del train
        runs = B.bench_training_scaling(X, y, bc["scaling_models"], cfg["models"], bc["n_jobs_list"],
                                        bc["repeats"], seed)
        runs["workload_rows"] = len(y)
        runs.to_csv(out / "training_runs.csv", index=False)
        agg = B.add_speedup(runs, "model")
        fits = {}
        for name, g in agg.groupby("model"):
            phys = g[g["threads"] <= 4]
            fits[name] = {"amdahl_f_physical_cores": B.fit_amdahl(phys["threads"], phys["speedup"]),
                          "amdahl_f_all_threads": B.fit_amdahl(g["threads"], g["speedup"])}
        agg.to_csv(out / "training_scaling.csv", index=False)
        save_json(fits, out / "amdahl_fit.json")
        log.info("Amdahl fits: %s", fits)

    if "shap" in args.part:
        log.info("Parallel SHAP benchmark")
        test = pd.read_parquet(P["processed_dir"] / "test.parquet")
        X = D.feature_matrix(D.stratified_subset(test, D.FAMILY_COL, bc["shap_rows"], seed), features)
        del test
        model = joblib.load(P["models_dir"] / "binary_rf.joblib")
        df = B.bench_parallel_shap(model, X, bc["parallel_inference_workers"], 1)
        df.to_csv(out / "shap_parallel_runs.csv", index=False)
        B.add_speedup(df, "model").to_csv(out / "shap_parallel_scaling.csv", index=False)

    if "batch" in args.part or "parallel" in args.part:
        test = pd.read_parquet(P["processed_dir"] / "test.parquet")
        X_te = D.feature_matrix(test.sample(n=min(len(test), bc["parallel_inference_rows"]),
                                            random_state=seed), features)
        del test
        models = {m: joblib.load(P["models_dir"] / f"multiclass_{m}.joblib") for m in bc["batch_models"]}
        pd.DataFrame([{"model": k, **B.model_tree_stats(v)} for k, v in models.items()]).to_csv(
            out / "model_structure.csv", index=False)
        if "batch" in args.part:
            log.info("Batch-size inference benchmark")
            df = B.bench_batch_inference(models, X_te, bc["batch_sizes"], bc["batch_n_jobs"],
                                         bc["batch_total_rows"], bc["batch_total_rows_small"])
            df.to_csv(out / "batch_inference.csv", index=False)
        if "parallel" in args.part:
            log.info("Data-parallel inference benchmark")
            par_models = {k: v for k, v in models.items() if k in ("logreg", "dtree", "rf")}
            df = B.bench_parallel_inference(par_models, X_te, bc["parallel_inference_workers"], bc["repeats"])
            df.to_csv(out / "parallel_inference_runs.csv", index=False)
            B.add_speedup(df, "model").to_csv(out / "parallel_inference_scaling.csv", index=False)

    save_json({"parts": args.part, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, out / "status.json")


if __name__ == "__main__":
    main()
