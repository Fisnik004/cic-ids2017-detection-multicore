"""Computational benchmarks: storage formats, parallel ingestion, multicore training scaling,
batch-size inference throughput and data-parallel inference."""
from __future__ import annotations

import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import curve_fit
from threadpoolctl import threadpool_limits

from . import data as D
from .models import build_model, final_estimator, set_n_jobs
from .profiling import measure

# scikit-learn caches the OpenMP thread count on first use, bounded by the CPUs the process may
# use at that moment. Prime it before any run pins the process to fewer CPUs; otherwise every
# later HGB fit stays single-threaded (threadpool_limits still sets the per-run count).
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads  # noqa: E402

_openmp_effective_n_threads()


# --------------------------------------------------------------------------- scaling laws
def amdahl_speedup(p, f):
    """Amdahl's law with parallel fraction f."""
    return 1.0 / ((1.0 - f) + f / p)


def fit_amdahl(p: np.ndarray, speedup: np.ndarray) -> float:
    """Least-squares estimate of the parallel fraction f from measured speedups."""
    (f,), _ = curve_fit(amdahl_speedup, np.asarray(p, float), np.asarray(speedup, float),
                        p0=[0.9], bounds=([0.0], [1.0]))
    return float(f)


def add_speedup(df: pd.DataFrame, group: str, p_col: str = "threads", t_col: str = "wall_s") -> pd.DataFrame:
    """Aggregate repeats and add speedup S(p)=T(1)/T(p) and efficiency E(p)=S(p)/p."""
    agg = df.groupby([group, p_col]).agg(
        wall_mean=(t_col, "mean"), wall_std=(t_col, "std"), cpu_s=("cpu_total_s", "mean"),
        parallelism=("effective_parallelism", "mean"), cpu_util=("cpu_util_mean_pct", "mean"),
        rss_peak_mb=("rss_peak_mb", "max"), freq_mhz=("freq_mean_mhz", "mean"), repeats=(t_col, "size"),
    ).reset_index()
    base = agg[agg[p_col] == 1].set_index(group)["wall_mean"]
    agg["speedup"] = agg.apply(lambda r: base[r[group]] / r["wall_mean"], axis=1)
    agg["efficiency"] = agg["speedup"] / agg[p_col]
    return agg


# --------------------------------------------------------------------------- storage
def _dir_size(paths) -> int:
    return sum(Path(p).stat().st_size for p in paths)


def bench_storage(table: pd.DataFrame, raw_files: list[Path], workdir: Path, repeats: int,
                  projection: list[str]) -> pd.DataFrame:
    """Compare raw CSV, cleaned CSV and Parquet (snappy, zstd) on size and read cost."""
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    # Raw CICFlowMeter CSVs, as distributed.
    for engine in ("c", "pyarrow"):
        for r in range(repeats):
            with measure() as m:
                n = sum(len(D.read_raw_csv(f, engine=engine)) for f in raw_files)
            rows.append({"format": f"raw CSV ({engine} parser)", "operation": "read all + parse", "repeat": r,
                         "size_mb": _dir_size(raw_files) / 2**20, "rows": n, **m.result.to_dict()})
            gc.collect()
    targets = {
        "cleaned CSV": workdir / "clean.csv",
        "Parquet (snappy)": workdir / "clean_snappy.parquet",
        "Parquet (zstd)": workdir / "clean_zstd.parquet",
    }
    with measure() as m:
        table.to_csv(targets["cleaned CSV"], index=False)
    rows.append({"format": "cleaned CSV", "operation": "write", "repeat": 0, **m.result.to_dict()})
    for fmt, comp in (("Parquet (snappy)", "snappy"), ("Parquet (zstd)", "zstd")):
        with measure() as m:
            table.to_parquet(targets[fmt], compression=comp, index=False)
        rows.append({"format": fmt, "operation": "write", "repeat": 0, **m.result.to_dict()})
    for fmt, path in targets.items():
        size = path.stat().st_size / 2**20
        for op, cols in (("read all columns", None), (f"read {len(projection)} columns", projection)):
            for r in range(repeats):
                with measure() as m:
                    if fmt.endswith("CSV"):
                        df = pd.read_csv(path, usecols=cols, engine="pyarrow")
                    else:
                        df = pd.read_parquet(path, columns=cols)
                rows.append({"format": fmt, "operation": op, "repeat": r, "size_mb": size, "rows": len(df),
                             **m.result.to_dict()})
                del df
                gc.collect()
    for r in rows:
        r.setdefault("size_mb", np.nan)
    return pd.DataFrame(rows)


def bench_dtype_memory(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """In-memory footprint of the feature matrix at different precisions."""
    n, k = len(table), len(features)
    return pd.DataFrame([
        {"dtype": "float64 (pandas default)", "rows": n, "features": k, "mb": n * k * 8 / 2**20},
        {"dtype": "float32 (used)", "rows": n, "features": k, "mb": n * k * 4 / 2**20},
    ])


# --------------------------------------------------------------------------- ingestion
def _ingest_one(path: str, out_dir: str, drop: list[str]) -> dict:
    t = time.perf_counter()
    df = D.read_raw_csv(path)
    df, st = D.clean_frame(df, drop)
    df.to_parquet(Path(out_dir) / (Path(path).stem + ".parquet"), compression="zstd", index=False)
    st.update({"file": Path(path).name, "seconds": time.perf_counter() - t, "pid": os.getpid()})
    return st


def bench_ingestion(raw_files: list[Path], out_dir: Path, workers_list: list[int], repeats: int,
                    drop: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse+clean+write each raw file as an independent task (a map stage), with a process pool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, tasks = [], []
    # Largest files first reduces the tail where one worker finishes alone.
    files = sorted(raw_files, key=lambda p: p.stat().st_size, reverse=True)
    for w in workers_list:
        for r in range(repeats):
            with measure() as m:
                if w == 1:
                    results = [_ingest_one(str(f), str(out_dir), drop) for f in files]
                else:
                    with ProcessPoolExecutor(max_workers=w) as pool:
                        results = list(pool.map(_ingest_one, [str(f) for f in files],
                                                [str(out_dir)] * len(files), [drop] * len(files)))
            rows.append({"workload": "ingest 8 CSV files", "threads": w, "repeat": r, **m.result.to_dict()})
            for t in results:
                tasks.append({"workers": w, "repeat": r, **t})
            gc.collect()
    return pd.DataFrame(rows), pd.DataFrame(tasks)


# --------------------------------------------------------------------------- training scaling
def bench_training_scaling(X: np.ndarray, y: np.ndarray, models: list[str], params: dict, threads: list[int],
                           repeats: int, seed: int) -> pd.DataFrame:
    rows = []
    for name in models:
        for p in threads:
            for r in range(repeats):
                model = build_model(name, params[name], n_jobs=p, seed=seed)
                with threadpool_limits(limits=p):
                    with measure() as m:
                        model.fit(X, y)
                rows.append({"model": name, "threads": p, "repeat": r, **m.result.to_dict()})
                del model
                gc.collect()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- batch inference
def bench_batch_inference(models: dict, X: np.ndarray, batch_sizes: list[int], threads: list[int],
                          total_rows: int, total_rows_small: int) -> pd.DataFrame:
    """Latency per batch and throughput for each model, batch size and thread count."""
    rows = []
    for name, model in models.items():
        for p in threads:
            set_n_jobs(model, p)
            with threadpool_limits(limits=p):
                for b in batch_sizes:
                    n_total = total_rows_small if b <= 8 else total_rows
                    n_batches = max(1, n_total // b)
                    model.predict(X[:b])                       # warm-up
                    lat = np.empty(n_batches)
                    with measure() as m:
                        for i in range(n_batches):
                            s = (i * b) % (len(X) - b)
                            t = time.perf_counter()
                            model.predict(X[s:s + b])
                            lat[i] = time.perf_counter() - t
                    n_rows = n_batches * b
                    rows.append({"model": name, "threads": p, "batch_size": b, "rows": n_rows,
                                 "throughput_rows_s": n_rows / lat.sum(),
                                 "latency_median_ms": 1000 * np.median(lat),
                                 "latency_p95_ms": 1000 * np.quantile(lat, 0.95),
                                 "per_row_us": 1e6 * lat.sum() / n_rows, **m.result.to_dict()})
        set_n_jobs(model, -1)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- data-parallel inference
def _predict_chunk(model, X):
    with threadpool_limits(limits=1):
        return model.predict(X)


def bench_parallel_inference(models: dict, X: np.ndarray, workers_list: list[int], repeats: int) -> pd.DataFrame:
    """Score X split into equal chunks across worker processes (each model single-threaded)."""
    rows = []
    for name, model in models.items():
        set_n_jobs(model, 1)
        for w in workers_list:
            chunks = np.array_split(X, w)
            for r in range(repeats):
                with measure() as m:
                    if w == 1:
                        _predict_chunk(model, X)
                    else:
                        Parallel(n_jobs=w, backend="loky")(delayed(_predict_chunk)(model, c) for c in chunks)
                rows.append({"model": name, "threads": w, "repeat": r, "rows": len(X),
                             "throughput_rows_s": len(X) / m.result.wall_s, **m.result.to_dict()})
        set_n_jobs(model, -1)
    return pd.DataFrame(rows)


def model_tree_stats(model) -> dict:
    """Size descriptors that relate inference cost to memory traffic."""
    est = final_estimator(model)
    trees = est.estimators_ if hasattr(est, "estimators_") else ([est] if hasattr(est, "tree_") else None)
    if trees is not None:
        states = [t.tree_.__getstate__() for t in trees]
        return {"trees": len(trees), "nodes_total": int(sum(t.tree_.node_count for t in trees)),
                "max_depth_mean": float(np.mean([t.tree_.max_depth for t in trees])),
                "in_memory_mb": sum(st["nodes"].nbytes + st["values"].nbytes for st in states) / 2**20}
    if hasattr(est, "_predictors"):
        preds = [pred for it in est._predictors for pred in it]
        return {"trees": len(preds), "nodes_total": int(sum(p.nodes.shape[0] for p in preds)),
                "max_depth_mean": np.nan, "in_memory_mb": sum(p.nodes.nbytes for p in preds) / 2**20}
    if hasattr(est, "coef_"):
        return {"trees": 0, "nodes_total": 0, "parameters": int(est.coef_.size + est.intercept_.size),
                "in_memory_mb": (est.coef_.nbytes + est.intercept_.nbytes) / 2**20}
    return {}


# --------------------------------------------------------------------------- parallel SHAP
def _shap_chunk(model, X):
    from .explain import shap_values_3d, tree_explainer  # noqa: PLC0415
    return shap_values_3d(tree_explainer(model), X)


def bench_parallel_shap(model, X: np.ndarray, workers_list: list[int], repeats: int = 1) -> pd.DataFrame:
    """TreeSHAP is single-threaded; split the flows to explain across worker processes."""
    rows = []
    set_n_jobs(model, 1)
    for w in workers_list:
        chunks = np.array_split(X, w)
        for r in range(repeats):
            with measure() as m:
                if w == 1:
                    _shap_chunk(model, X)
                else:
                    Parallel(n_jobs=w, backend="loky")(delayed(_shap_chunk)(model, c) for c in chunks)
            rows.append({"model": "rf", "threads": w, "repeat": r, "rows": len(X),
                         "flows_per_s": len(X) / m.result.wall_s, **m.result.to_dict()})
    set_n_jobs(model, -1)
    return pd.DataFrame(rows)


def karp_flatt(speedup, p) -> np.ndarray:
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p) (Karp & Flatt, 1990).
    A value that grows with p indicates growing parallel overhead rather than fixed serial code."""
    speedup, p = np.asarray(speedup, float), np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = (1 / speedup - 1 / p) / (1 - 1 / p)
    return np.where(p > 1, e, np.nan)


# --------------------------------------------------------------------------- revision: controlled scaling
def bench_scaling_controlled(X, y, name: str, params: dict, threads: list[int], repeats: int, warmup: int,
                             seed: int, pin: bool = True, tag: str = "") -> pd.DataFrame:
    """Training time at p threads with the process pinned to p CPUs (physical cores first),
    `warmup` untimed fits per p, then `repeats` timed fits. Records the effective clock frequency,
    page faults and the load of other programs just before each run."""
    from .profiling import background_load, pinned  # noqa: PLC0415
    rows = []
    for p in threads:
        with pinned(p if pin else None), threadpool_limits(limits=p):
            for r in range(-warmup, repeats):
                model = build_model(name, params, n_jobs=p, seed=seed)
                bg = background_load(0.5)
                with measure() as m:
                    model.fit(X, y)
                if r >= 0:
                    rows.append({"model": name, "condition": tag, "threads": p, "repeat": r,
                                 "rows": len(y), **bg, **m.result.to_dict()})
                del model
                gc.collect()
    return pd.DataFrame(rows)


def scaling_summary(df: pd.DataFrame, keys=("model", "condition")) -> pd.DataFrame:
    """Mean over repeats, speedup S(p), efficiency, Karp-Flatt serial fraction, busy cores and
    the effective frequency."""
    keys = list(keys)
    agg = df.groupby(keys + ["threads"]).agg(
        wall_mean=("wall_s", "mean"), wall_std=("wall_s", "std"), wall_min=("wall_s", "min"),
        cpu_s=("cpu_total_s", "mean"), busy_cores=("effective_parallelism", "mean"),
        rss_peak_mb=("rss_peak_mb", "max"), freq_eff_mhz=("freq_eff_mean_mhz", "mean"),
        page_faults=("page_faults", "mean"), bg_cpu_pct=("bg_cpu_pct", "mean"), repeats=("wall_s", "size"),
    ).reset_index()
    base = agg[agg["threads"] == 1].set_index(keys)["wall_mean"]
    agg["speedup"] = [base[tuple(r[k] for k in keys)] / r["wall_mean"] for _, r in agg.iterrows()]
    agg["efficiency"] = agg["speedup"] / agg["threads"]
    agg["karp_flatt"] = karp_flatt(agg["speedup"], agg["threads"])
    agg["cpu_s_per_speedup"] = agg["busy_cores"] / agg["speedup"]
    return agg


def bench_memory_bandwidth(threads: list[int], mb_per_thread: int = 256, repeats: int = 5) -> pd.DataFrame:
    """STREAM-like copy bandwidth: each thread copies its own array (numpy releases the GIL),
    pinned to p CPUs physical cores first. Counts read + write bytes."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from .profiling import pinned  # noqa: PLC0415
    n = mb_per_thread * 2**20 // 8
    rows = []
    for p in threads:
        src = [np.ones(n) for _ in range(p)]
        dst = [np.empty(n) for _ in range(p)]
        with pinned(p), ThreadPoolExecutor(p) as ex:
            list(ex.map(lambda i: np.copyto(dst[i], src[i]), range(p)))        # warm-up, page in
            for r in range(repeats):
                t = time.perf_counter()
                list(ex.map(lambda i: np.copyto(dst[i], src[i]), range(p)))
                dt = time.perf_counter() - t
                rows.append({"threads": p, "repeat": r, "gb_per_s": 2 * p * n * 8 / dt / 1e9})
        del src, dst
        gc.collect()
    return pd.DataFrame(rows)


def bench_forest_size(X, y, X_inf, sizes: list[int], params: dict, seed: int, rows_inf: int = 65536,
                      batch: int = 4096, repeats: int = 5) -> pd.DataFrame:
    """Inference cost against forest size: does throughput per tree fall once the forest's node
    arrays outgrow the L2/L3 caches?"""
    from .profiling import pinned  # noqa: PLC0415
    big = build_model("rf", {**params, "n_estimators": max(sizes)}, n_jobs=-1, seed=seed).fit(X, y)
    est_all = list(big.estimators_)
    rows = []
    Xi = X_inf[:rows_inf]
    for k in sizes:
        big.estimators_ = est_all[:k]
        big.n_estimators = k
        st = model_tree_stats(big)
        for p in (1, 4):
            big.set_params(n_jobs=p)
            with pinned(p), threadpool_limits(limits=p):
                big.predict(Xi[:batch])
                for r in range(repeats):
                    t = time.perf_counter()
                    for s in range(0, len(Xi), batch):
                        big.predict(Xi[s:s + batch])
                    dt = time.perf_counter() - t
                    rows.append({"trees": k, "threads": p, "repeat": r, "in_memory_mb": st["in_memory_mb"],
                                 "nodes_total": st["nodes_total"], "flows_per_s": len(Xi) / dt,
                                 "us_per_flow_per_tree": 1e6 * dt / len(Xi) / k})
    big.estimators_ = est_all
    return pd.DataFrame(rows)


def _noop(i):
    return os.getpid()


def bench_ingestion_v2(raw_files, out_dir: Path, workers_list: list[int], repeats: int, drop: list[str],
                       warmup: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parallel ingestion with the pool start-up cost timed separately and page faults and
    free memory recorded. Each repeat creates a fresh pool so start-up is part of every run."""
    from .profiling import background_load  # noqa: PLC0415
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, tasks = [], []
    files = sorted(raw_files, key=lambda p: p.stat().st_size, reverse=True)
    for w in workers_list:
        for r in range(-warmup, repeats):
            bg = background_load(0.5)
            startup = 0.0
            with measure() as m:
                if w == 1:
                    results = [_ingest_one(str(f), str(out_dir), drop) for f in files]
                else:
                    t = time.perf_counter()
                    with ProcessPoolExecutor(max_workers=w) as pool:
                        list(pool.map(_noop, range(w)))
                        startup = time.perf_counter() - t
                        results = list(pool.map(_ingest_one, [str(f) for f in files],
                                                [str(out_dir)] * len(files), [drop] * len(files)))
            if r >= 0:
                busy = sum(t_["seconds"] for t_ in results)
                rows.append({"workload": "ingest 8 CSV files", "threads": w, "repeat": r, "pool_startup_s": startup,
                             "task_seconds_sum": busy, **bg, **m.result.to_dict()})
                for t_ in results:
                    tasks.append({"workers": w, "repeat": r, **t_})
            gc.collect()
    return pd.DataFrame(rows), pd.DataFrame(tasks)
