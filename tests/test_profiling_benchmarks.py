import time

import numpy as np
import pandas as pd
import pytest

from ids_research import benchmarks as B
from ids_research.models import build_model
from ids_research.profiling import measure, system_info


def test_measure_records_time_and_memory():
    with measure(interval=0.02) as m:
        buf = np.ones((2_000_000,), dtype=np.float64)   # ~15 MB
        time.sleep(0.1)
        buf.sum()
    r = m.result
    assert r.wall_s >= 0.1
    assert r.rss_peak_mb >= r.rss_start_mb
    assert r.samples >= 1
    d = r.to_dict()
    assert {"wall_s", "cpu_total_s", "effective_parallelism", "rss_peak_mb"} <= d.keys()


def test_system_info_has_hardware_fields():
    info = system_info()
    assert info["cpu_logical_cores"] >= info["cpu_physical_cores"] >= 1
    assert "numpy" in info["packages"]


def test_amdahl_fit_recovers_parallel_fraction():
    p = np.array([1, 2, 4, 8])
    s = B.amdahl_speedup(p, 0.9)
    assert B.fit_amdahl(p, s) == pytest.approx(0.9, abs=1e-3)


def test_add_speedup_baseline_is_one():
    df = pd.DataFrame({"model": ["rf"] * 4, "threads": [1, 1, 2, 2], "wall_s": [10, 10, 5, 5],
                       "cpu_total_s": 1, "effective_parallelism": 1, "cpu_util_mean_pct": 1,
                       "rss_peak_mb": 1, "freq_mean_mhz": 1})
    agg = B.add_speedup(df, "model")
    assert agg.loc[agg.threads == 1, "speedup"].item() == 1
    assert agg.loc[agg.threads == 2, "efficiency"].item() == pytest.approx(1.0)


def test_batch_and_parallel_inference_smoke(toy_xy):
    X, y = toy_xy
    model = build_model("rf", {"n_estimators": 5}, n_jobs=1, seed=0).fit(X, y)
    df = B.bench_batch_inference({"rf": model}, X, [1, 64], [1, 2], total_rows=128, total_rows_small=8)
    assert len(df) == 4 and (df["throughput_rows_s"] > 0).all()
    par = B.bench_parallel_inference({"rf": model}, X, [1, 2], repeats=1)
    assert len(par) == 2
    assert B.model_tree_stats(model)["trees"] == 5


def test_training_scaling_smoke(toy_xy):
    X, y = toy_xy
    df = B.bench_training_scaling(X, y, ["rf"], {"rf": {"n_estimators": 8}}, [1, 2], repeats=1, seed=0)
    assert set(df["threads"]) == {1, 2}


def test_ingestion_pipeline(raw_csv, tmp_path):
    runs, tasks = B.bench_ingestion([raw_csv], tmp_path / "out", [1, 2], 1, ["Destination Port"])
    assert len(runs) == 2 and (tasks["rows_out"] == 5).all()
    assert (tmp_path / "out" / (raw_csv.stem + ".parquet")).exists()


def test_parallel_shap_smoke(toy_xy):
    X, y = toy_xy
    model = build_model("rf", {"n_estimators": 5}, n_jobs=1, seed=0).fit(X, y)
    df = B.bench_parallel_shap(model, X[:40], [1, 2])
    assert list(df["threads"]) == [1, 2] and (df["flows_per_s"] > 0).all()


def test_reused_worker_cpu_is_not_double_counted():
    """Workers kept alive between measurements must only contribute CPU time used inside the block."""
    from joblib import Parallel, delayed

    def burn(n):
        s = 0
        for i in range(n):
            s += i * i
        return s

    Parallel(n_jobs=2, backend="loky")(delayed(burn)(3_000_000) for _ in range(4))   # warm the pool
    with measure(interval=0.05) as m:
        Parallel(n_jobs=2, backend="loky")(delayed(burn)(10) for _ in range(2))      # almost no work
    assert m.result.cpu_total_s < 0.5
