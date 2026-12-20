import numpy as np
import pandas as pd
import pytest

from ids_research import data as D


def test_normalise_label_fixes_cp1252_dash():
    assert D.normalise_label("Web Attack \x96 Brute Force") == "Web Attack - Brute Force"
    assert D.normalise_label("  BENIGN ") == "BENIGN"


def test_day_from_filename():
    assert D.day_from_filename("Wednesday-workingHours.pcap_ISCX.csv") == "Wednesday"


def test_read_raw_csv_strips_headers_and_casts(raw_csv):
    df = D.read_raw_csv(raw_csv)
    assert "Destination Port" in df.columns and "Label" in df.columns
    feats = D.feature_columns(df)
    assert all(df[c].dtype == np.float32 for c in feats)
    assert "Web Attack - XSS" in set(df["Label"].astype(str))
    assert set(df["Day"].astype(str)) == {"Tuesday"}


def test_clean_frame_drops_invalid_rows_and_columns(raw_csv):
    df = D.read_raw_csv(raw_csv)
    clean, st = D.clean_frame(df, ["Destination Port", "Fwd Header Length.1"])
    assert st["rows_nan_or_inf"] == 2
    assert len(clean) == 5
    assert "Destination Port" not in clean.columns
    assert np.isfinite(clean[D.feature_columns(clean)].to_numpy()).all()


def test_deduplicate_removes_exact_and_conflicting(raw_csv):
    df = D.read_raw_csv(raw_csv)
    clean, _ = D.clean_frame(df, ["Destination Port", "Fwd Header Length.1"])
    dd, st = D.deduplicate(clean)
    assert st["exact_duplicates_removed"] == 1
    assert st["conflicting_label_rows_removed"] == 2          # DDoS vs BENIGN with identical features
    feats = D.feature_columns(dd)
    assert not dd.duplicated(subset=feats).any()


def test_add_targets_rejects_unknown_labels(raw_csv, family_map):
    df = D.read_raw_csv(raw_csv)
    out = D.add_targets(df.copy(), family_map)
    assert set(out["IsAttack"]) == {0, 1}
    with pytest.raises(ValueError):
        D.add_targets(df.copy(), {"BENIGN": "Benign"})


def _frame(n_per_class):
    rows = []
    for k, (cls, n) in enumerate(n_per_class.items()):
        for i in range(n):
            rows.append({"f1": float(i), "f2": float(k * 1000 + i), "Label": cls, "Family": cls,
                         "Day": "Monday", "IsAttack": int(cls != "Benign")})
    return pd.DataFrame(rows)


def test_split_is_stratified_and_disjoint():
    df = _frame({"Benign": 500, "DoS": 100, "Bot": 20})
    tr, te = D.split_train_test(df, 0.3, seed=1)
    assert len(tr) + len(te) == len(df)
    key = lambda d: set(map(tuple, d[["f1", "f2"]].to_numpy()))
    assert not key(tr) & key(te)                                  # no shared records
    for cls in ("Benign", "DoS", "Bot"):
        assert (te["Family"] == cls).sum() > 0
        frac = (te["Family"] == cls).sum() / (df["Family"] == cls).sum()
        assert abs(frac - 0.3) < 0.05


def test_stratified_sample_keeps_small_classes():
    df = _frame({"Benign": 1000, "DoS": 400, "Bot": 7})
    s = D.stratified_sample(df, "Family", fraction=0.25, keep_all_below=50, seed=0)
    counts = s["Family"].value_counts()
    assert counts["Bot"] == 7
    assert counts["Benign"] == 250 and counts["DoS"] == 100


def test_stratified_subset_size_and_floor():
    df = _frame({"Benign": 1000, "DoS": 100, "Bot": 3})
    s = D.stratified_subset(df, "Family", 200, seed=0, min_per_class=3)
    assert 195 <= len(s) <= 210
    assert (s["Family"] == "Bot").sum() == 3


def test_constant_features_from_train_only():
    df = _frame({"Benign": 10, "DoS": 10})
    df["const"] = 1.0
    assert D.constant_features(df) == ["const"]
