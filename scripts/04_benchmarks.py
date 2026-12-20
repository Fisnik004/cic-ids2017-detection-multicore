"""Stage 4 (revision): controlled computer-architecture benchmarks on this machine.

Usage: python scripts/04_benchmarks.py [--part storage ingestion bandwidth training turbo omp forest batch]
Run with no other heavy programs open. Every configuration gets one untimed warm-up run and
five timed runs; threads are pinned to physical cores first (logical CPUs 0,2,4,6 then 1,3,5,7);
the load of other programs and the effective clock frequency are recorded with every run.

Controls added for the revision:
  turbo      maximum processor state 99% (turbo boost off), restored afterwards
  training   also on a cache-resident workload (~2 MB matrix; L3 is 8 MB)
  omp        HGB with OMP_WAIT_POLICY=PASSIVE vs the default, each in a fresh process
  bandwidth  STREAM-like copy bandwidth at 1..8 threads (context for the memory hypothesis)
  forest     random-forest inference cost against forest size (cache footprint)
The v1 script is kept as scripts/04_benchmarks_v1.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np  # noqa: F401
import pandas as pd

from ids_research import benchmarks as B
from ids_research import data as D
from ids_research.config import get_logger, load_config, load_json, save_json, set_seed
from ids_research.profiling import max_processor_state, max_state, system_info

log = get_logger("benchmarks")
ALL_PARTS = ["storage", "ingestion", "bandwidth", "training", "turbo", "omp", "forest", "batch"]
CFG = load_config()
P = CFG["paths"]
BC = CFG["benchmarks"]
SEED = CFG["experiments"]["seeds"][0]
OUT = P["results_dir"] / "benchmarks"
OUT.mkdir(parents=True, exist_ok=True)
FEATURES = load_json(P["processed_dir"] / "features.json")["features"]


def model_params(name: str) -> dict:
    """Configured parameters overridden by the validation-selected setting (random protocol,
    multiclass), so the benchmarked models are the evaluated ones."""
    p = dict(CFG["models"][name])
    sel = P["results_dir"] / "metrics" / "selected.json"
    if sel.exists():
        p.update(json.load(open(sel))["random"]["multiclass"][name])
    return p


def workload(rows: int):
    train = pd.read_parquet(P["processed_dir"] / "train_sample.parquet")
    wl = D.stratified_subset(train, D.FAMILY_COL, rows, SEED)
    return D.feature_matrix(wl, FEATURES), D.target_vector(wl, "multiclass")


def threads_for(name: str, lst: list[int]) -> list[int]:
    return [p for p in lst if name != "hgb" or p <= BC["hgb_max_threads"]]


MODELS = list(BC["scaling_models"])


def merge_runs(path, df: pd.DataFrame) -> pd.DataFrame:
    """Replace the rows of the re-run models/conditions in an existing results file."""
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(df["model"], df["condition"]))
        old = old[[k not in key for k in zip(old["model"], old["condition"])]]
        df = pd.concat([old, df], ignore_index=True)
    return df


def run_scaling(X, y, tag: str, threads: list[int]) -> pd.DataFrame:
    frames = []
    for name in MODELS:
        log.info("scaling %s %s on %d rows", tag, name, len(y))
        frames.append(B.bench_scaling_controlled(X, y, name, model_params(name), threads_for(name, threads),
                                                 BC["repeats"], BC["warmup"], SEED, BC["pin_affinity"], tag))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=ALL_PARTS)
    ap.add_argument("--omp-tag", default=None, help=argparse.SUPPRESS)   # child mode for the omp part
    ap.add_argument("--models", nargs="+", default=None, help="scaling models to (re)run; rows are merged")
    args = ap.parse_args()
    if args.models:
        MODELS[:] = args.models
    set_seed(SEED)

    if args.omp_tag:                                   # child: HGB scaling under the inherited env
        X, y = workload(BC["workload_rows"])
        df = B.bench_scaling_controlled(X, y, "hgb", model_params("hgb"), [1, 2, 4], BC["repeats"],
                                        BC["warmup"], SEED, BC["pin_affinity"], args.omp_tag)
        df.to_csv(OUT / f"omp_{args.omp_tag}.csv", index=False)
        return

    info = system_info()
    info["max_processor_state_at_start"] = max_processor_state()
    save_json(info, OUT / "system_info_benchmarks.json")
    raw_files = D.list_raw_files(P["raw_dir"])
    work = P["interim_dir"] / "bench"

    if "storage" in args.part:
        log.info("Storage benchmark")
        table = pd.concat([pd.read_parquet(P["processed_dir"] / "train.parquet"),
                           pd.read_parquet(P["processed_dir"] / "test.parquet")], ignore_index=True)
        projection = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                      "Flow Bytes/s", "Packet Length Mean", D.FAMILY_COL]
        B.bench_storage(table, raw_files, work, BC["repeats"], projection).to_csv(OUT / "storage.csv", index=False)
        B.bench_dtype_memory(table, FEATURES).to_csv(OUT / "dtype_memory.csv", index=False)
        del table
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)

    if "ingestion" in args.part:
        log.info("Parallel ingestion benchmark")
        runs, tasks = B.bench_ingestion_v2(raw_files, work / "partitioned", BC["ingestion_workers"],
                                           BC["repeats"], CFG["data"]["drop_features"], BC["warmup"])
        runs.to_csv(OUT / "ingestion_runs.csv", index=False)
        tasks.to_csv(OUT / "ingestion_tasks.csv", index=False)
        shutil.rmtree(work, ignore_errors=True)

    if "bandwidth" in args.part:
        log.info("Memory bandwidth")
        B.bench_memory_bandwidth(list(range(1, 9))).to_csv(OUT / "memory_bandwidth.csv", index=False)

    if "training" in args.part:
        X, y = workload(BC["workload_rows"])
        df = run_scaling(X, y, "default", BC["n_jobs_list"])
        Xs, ys = workload(BC["cache_resident_rows"])
        df = pd.concat([df, run_scaling(Xs, ys, "cache_resident", BC["n_jobs_list"])], ignore_index=True)
        merge_runs(OUT / "training_runs.csv", df).to_csv(OUT / "training_runs.csv", index=False)
        save_json({"default_mb": X.nbytes / 2**20, "cache_resident_mb": Xs.nbytes / 2**20,
                   "default_rows": len(y), "cache_resident_rows": len(ys)}, OUT / "workload_sizes.json")

    if "turbo" in args.part:
        X, y = workload(BC["workload_rows"])
        with max_state(99):
            log.info("turbo off: max processor state %d", max_processor_state())
            df = run_scaling(X, y, "turbo_off", [1, 2, 4, 8])
        log.info("restored max processor state %d", max_processor_state())
        merge_runs(OUT / "training_runs_turbo_off.csv", df).to_csv(OUT / "training_runs_turbo_off.csv", index=False)

    if "omp" in args.part:
        for tag, policy in (("default", None), ("passive", "PASSIVE")):
            env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}
            if policy:
                env["OMP_WAIT_POLICY"] = policy
            log.info("OMP child %s", tag)
            subprocess.run([sys.executable, __file__, "--omp-tag", tag], env=env, check=True)

    if "forest" in args.part:
        log.info("Forest-size inference benchmark")
        X, y = workload(BC["workload_rows"])
        test = pd.read_parquet(P["processed_dir"] / "test.parquet")
        Xi = D.feature_matrix(test.sample(n=65536, random_state=SEED), FEATURES)
        del test
        B.bench_forest_size(X, y, Xi, BC["forest_sizes"], model_params("rf"), SEED,
                            repeats=BC["repeats"]).to_csv(OUT / "forest_size.csv", index=False)

    if "batch" in args.part:
        log.info("Batch-size inference benchmark")
        test = pd.read_parquet(P["processed_dir"] / "test.parquet")
        X_te = D.feature_matrix(test.sample(n=min(len(test), BC["parallel_inference_rows"]), random_state=SEED),
                                FEATURES)
        del test
        models = {m: joblib.load(P["models_dir"] / f"multiclass_{m}.joblib") for m in BC["batch_models"]}
        pd.DataFrame([{"model": k, **B.model_tree_stats(v)} for k, v in models.items()]).to_csv(
            OUT / "model_structure.csv", index=False)
        B.bench_batch_inference(models, X_te, BC["batch_sizes"], BC["batch_n_jobs"], BC["batch_total_rows"],
                                BC["batch_total_rows_small"]).to_csv(OUT / "batch_inference.csv", index=False)

    save_json({"parts": args.part, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "max_processor_state_at_end": max_processor_state()}, OUT / "status.json")


if __name__ == "__main__":
    main()
