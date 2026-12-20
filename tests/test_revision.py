"""Tests for the functions added in revision 1 (temporal split, float64 de-duplication,
timestamps, paired statistics, Karp-Flatt, CPU ordering)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from ids_research import data as D
from ids_research import evaluate as E
from ids_research.benchmarks import karp_flatt
from ids_research.profiling import core_topology, physical_first_cpus


def test_parse_timestamps_12h_clock_and_seconds():
    ts = D.parse_timestamps(pd.Series(["7/7/2017 4:06", "7/7/2017 9:15", "03/07/2017 02:40:14", "4/7/2017 12:30"]))
    assert list(ts.dt.hour) == [16, 9, 14, 12]
    assert ts.iloc[0].day == 7 and ts.iloc[0].month == 7           # day-first
    assert ts.iloc[2].second == 14


def test_dedup_keeps_first_copy_and_drops_conflicts():
    feats = pd.DataFrame({"a": [1.0, 1.0, 2.0, 2.0, 3.0], "b": [0.0, 0.0, 5.0, 5.0, 1.0]})
    lab = pd.Series(["x", "x", "x", "y", "z"])
    keep, st = D.dedup_mask(*D.full_and_feature_hashes(feats, lab))
    assert keep.tolist() == [True, False, False, False, True]
    assert st == {"exact_duplicates_removed": 1, "conflicting_label_rows_removed": 2, "rows_out": 2}


def test_float32_merges_values_float64_keeps_apart():
    a = np.array([0.1234567890123, 0.1234567890124])
    lab = pd.Series(["x", "x"])
    k64, _ = D.dedup_mask(*D.full_and_feature_hashes(pd.DataFrame({"r": a}), lab))
    k32, _ = D.dedup_mask(*D.full_and_feature_hashes(pd.DataFrame({"r": a.astype(np.float32)}), lab))
    assert k64.sum() == 2 and k32.sum() == 1


def test_temporal_split_puts_latest_share_of_each_group_in_test():
    t = pd.to_datetime(["2017-07-03 09:00"] * 0 + [f"2017-07-03 09:{m:02d}" for m in range(10)]
                       + [f"2017-07-04 10:{m:02d}" for m in range(10)])
    df = pd.DataFrame({D.TIME_COL: t[::-1], D.DAY_COL: ["Mon"] * 10 + ["Tue"] * 10,
                       D.LABEL_COL: ["BENIGN"] * 20})
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    m = D.temporal_split(df, 0.3)
    assert m.sum() == 6
    for day, g in df.groupby(D.DAY_COL):
        tr, te = g.loc[~m[g.index]], g.loc[m[g.index]]
        assert len(te) == 3 and tr[D.TIME_COL].max() < te[D.TIME_COL].min()


def test_macro_f1_subset_and_rare_counts():
    y = np.array(["A"] * 50 + ["B"] * 40 + ["R"] * 3)
    p = y.copy()
    p[:5] = "B"
    p[-1] = "A"
    assert E.macro_f1_subset(y, p, ["A", "B"]) == pytest.approx(f1_score(y, p, labels=["A", "B"], average="macro"))
    rc = E.rare_class_counts(y, p, ["R"])
    assert rc == {"R_detected": 2, "R_total": 3, "R_false_pred": 0}


def test_paired_bootstrap_point_matches_sklearn_and_is_paired():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 3000)
    a = y.copy()
    a[rng.random(3000) < 0.05] ^= 1
    b = a.copy()
    b[rng.random(3000) < 0.05] ^= 1
    ci, d = E.paired_bootstrap(y, {"a": a, "b": b}, "binary", n_resamples=300, seed=0)
    assert ci.set_index("model").loc["a", "point"] == pytest.approx(f1_score(y, a))
    row = d.iloc[0]
    assert row.diff_point == pytest.approx(f1_score(y, a) - f1_score(y, b))
    assert row.diff_ci_low <= row.diff_point <= row.diff_ci_high
    assert E.mcnemar(y, a, a)["p_mcnemar"] == 1.0


def test_karp_flatt():
    e = karp_flatt([1.0, 2.0, 1.6], [1, 2, 2])
    assert np.isnan(e[0]) and e[1] == pytest.approx(0.0) and e[2] == pytest.approx(0.25)


def test_physical_first_order_covers_all_cpus_once():
    order = physical_first_cpus()
    cores = core_topology()
    assert sorted(order) == sorted(c for core in cores for c in core)
    assert order[: len(cores)] == [core[0] for core in cores]
