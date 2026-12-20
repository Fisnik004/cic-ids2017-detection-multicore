"""Loading, cleaning, de-duplication and splitting of CIC-IDS2017 flow records.

Order of operations (chosen to prevent leakage):
1. Per-file parse: strip header whitespace, fix label encoding, cast features to float32.
2. Row-level validity: +/-inf -> NaN, drop rows with any NaN (label-independent rule).
3. De-duplication on the full record (features + label), then removal of feature
   vectors that occur with more than one label (they cannot be learned consistently).
4. Stratified train/test split.
5. Anything learned from data (constant-feature removal, scaling, sampling) is fitted
   on the training split only.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COL = "Label"
FAMILY_COL = "Family"
DAY_COL = "Day"
BINARY_COL = "IsAttack"
META_COLS = [LABEL_COL, FAMILY_COL, DAY_COL, BINARY_COL]
# identifiers from GeneratedLabelledFlows and the stored time-split flag: never features
ID_COLS = ["Timestamp", "Source IP", "Destination IP", "TemporalTest"]

_NON_ASCII = re.compile(r"\s*[^\x00-\x7f]+\s*")


def normalise_label(label: str) -> str:
    """'Web Attack \x96 Brute Force' -> 'Web Attack - Brute Force'."""
    label = _NON_ASCII.sub(" - ", str(label).strip())
    return re.sub(r"\s+", " ", label)


def day_from_filename(path: str | Path) -> str:
    stem = Path(path).name.split(".")[0]          # e.g. Friday-WorkingHours-Afternoon-DDos
    return stem.split("-")[0].capitalize()          # Friday


def read_raw_csv(path: str | Path, engine: str = "c", dtype=np.float32) -> pd.DataFrame:
    """Parse one raw CICFlowMeter CSV into features (float32 by default) plus Label and Day.

    Data preparation reads float64 so that de-duplication sees the original values; the
    benchmarks and the dashboard use the float32 default."""
    kwargs = {"encoding": "latin-1"}
    if engine == "pyarrow":
        kwargs["engine"] = "pyarrow"
    else:
        kwargs["low_memory"] = False
    df = pd.read_csv(path, **kwargs)
    df.columns = [c.strip() for c in df.columns]
    labels = df.pop(LABEL_COL).map(normalise_label)
    feats = df.apply(pd.to_numeric, errors="coerce").astype(dtype)
    feats[LABEL_COL] = labels.astype("category")
    feats[DAY_COL] = day_from_filename(getattr(path, "name", path))   # path or uploaded file object
    feats[DAY_COL] = feats[DAY_COL].astype("category")
    return feats


def list_raw_files(raw_dir: str | Path) -> list[Path]:
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    return files


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and c not in ID_COLS]


def clean_frame(df: pd.DataFrame, drop_features: Iterable[str]) -> tuple[pd.DataFrame, dict]:
    """Drop configured columns and rows with NaN/inf feature values."""
    stats: dict = {"rows_in": int(len(df))}
    df = df.drop(columns=[c for c in drop_features if c in df.columns])
    feats = feature_columns(df)
    values = df[feats].to_numpy()
    bad = ~np.isfinite(values).all(axis=1)
    stats["rows_nan_or_inf"] = int(bad.sum())
    df = df.loc[~bad].reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def row_hashes(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """64-bit hash per row over `columns` (memory-light alternative to DataFrame.duplicated)."""
    return pd.util.hash_pandas_object(df[columns], index=False).to_numpy()


TIME_COL = "Timestamp"
SRC_IP, DST_IP = "Source IP", "Destination IP"


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """CIC-IDS2017 GeneratedLabelledFlows timestamps -> datetime.

    The files use day-first dates and a 12-hour clock without AM/PM ('7/7/2017 4:06' is
    16:06; Monday also has seconds, '03/07/2017 02:40:14'). Capture ran from about 08:00 to
    17:00, so hours below 8 are afternoon hours."""
    s = raw.astype(str).str.strip()
    ts = pd.to_datetime(s, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    miss = ts.isna()
    ts[miss] = pd.to_datetime(s[miss], format="%d/%m/%Y %H:%M", errors="coerce")
    if ts.isna().any():
        raise ValueError(f"unparsed timestamps, e.g. {s[ts.isna()].iloc[0]!r}")
    pm = ts.dt.hour < 8
    ts[pm] = ts[pm] + pd.Timedelta(hours=12)
    return ts


def read_identifiers(ml_path: str | Path, tl_dir: str | Path) -> pd.DataFrame:
    """Timestamp and IP addresses for the rows of one MachineLearningCSV file.

    GeneratedLabelledFlows ('TrafficLabelling') holds the same flows in the same order plus
    identifier columns; its Thursday web-attack file also has empty rows, which are dropped.
    The rows are matched by position and the match is checked on flow duration, packet
    counts and label."""
    name = Path(ml_path).name
    cols = ["Source IP", "Destination IP", "Timestamp", "Flow Duration", "Total Fwd Packets",
            "Total Backward Packets", "Label"]
    tl = pd.read_csv(Path(tl_dir) / name, encoding="latin-1", low_memory=False,
                     usecols=lambda c: c.strip() in cols)
    tl.columns = [c.strip() for c in tl.columns]
    tl = tl[cols].dropna(how="all").reset_index(drop=True)
    ml = pd.read_csv(ml_path, encoding="latin-1", low_memory=False,
                     usecols=lambda c: c.strip() in cols)
    ml.columns = [c.strip() for c in ml.columns]
    if len(ml) != len(tl):
        raise ValueError(f"{name}: {len(ml)} rows in MachineLearningCSV, {len(tl)} in TrafficLabelling")
    for c in ("Flow Duration", "Total Fwd Packets", "Total Backward Packets"):
        if not np.array_equal(pd.to_numeric(ml[c]).to_numpy(), pd.to_numeric(tl[c]).to_numpy()):
            raise ValueError(f"{name}: rows do not align on {c}")
    if not (ml["Label"].map(normalise_label).to_numpy() == tl["Label"].map(normalise_label).to_numpy()).all():
        raise ValueError(f"{name}: rows do not align on Label")
    return pd.DataFrame({TIME_COL: parse_timestamps(tl["Timestamp"]),
                         SRC_IP: tl["Source IP"].astype(str).str.strip(),
                         DST_IP: tl["Destination IP"].astype(str).str.strip()})


def full_and_feature_hashes(values: pd.DataFrame, labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """64-bit hash of each feature vector, and of feature vector plus label."""
    h_feat = pd.util.hash_pandas_object(values, index=False).to_numpy()
    h_full = pd.util.hash_pandas_object(
        pd.DataFrame({"f": h_feat, "y": labels.astype(str).to_numpy()}), index=False).to_numpy()
    return h_full, h_feat


def dedup_mask(h_full: np.ndarray, h_feat: np.ndarray) -> tuple[np.ndarray, dict]:
    """Rows to keep: first copy of each record, then no feature vector with two labels.

    Rows must already be in the order in which the first copy should win (here: time)."""
    keep = ~pd.Series(h_full).duplicated().to_numpy()
    n_dup = int((~keep).sum())
    hf, hl = h_feat[keep], h_full[keep]
    n_lab = pd.Series(hl).groupby(hf).transform("nunique").to_numpy()
    conflict = np.zeros(len(h_full), bool)
    conflict[np.flatnonzero(keep)[n_lab > 1]] = True
    keep &= ~conflict
    return keep, {"exact_duplicates_removed": n_dup, "conflicting_label_rows_removed": int(conflict.sum()),
                  "rows_out": int(keep.sum())}


def temporal_split(df: pd.DataFrame, test_size: float, groups=(DAY_COL, LABEL_COL)) -> np.ndarray:
    """Boolean test mask: within each (day, label) group the latest `test_size` share of flows,
    ordered by timestamp (minute resolution) and then by position in the published file."""
    test = np.zeros(len(df), bool)
    order = np.lexsort((np.arange(len(df)), df[TIME_COL].to_numpy()))
    ranked = df.iloc[order]
    for _, idx in ranked.groupby(list(groups), observed=True, sort=False).indices.items():
        rows = order[idx]                       # positions in df, already in time order
        n_test = int(round(len(rows) * test_size))
        if n_test:
            test[rows[len(rows) - n_test:]] = True
    return test


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate records, then feature vectors that carry conflicting labels."""
    feats = feature_columns(df)
    stats: dict = {"rows_in": int(len(df))}
    h_feat = row_hashes(df, feats)
    h_full = pd.util.hash_pandas_object(
        pd.DataFrame({"f": h_feat, "y": df[LABEL_COL].astype(str).to_numpy()}), index=False
    ).to_numpy()
    keep = ~pd.Series(h_full).duplicated().to_numpy()
    stats["exact_duplicates_removed"] = int((~keep).sum())
    df = df.loc[keep].reset_index(drop=True)
    h_feat = h_feat[keep]
    n_labels = pd.Series(df[LABEL_COL].astype(str).to_numpy()).groupby(h_feat).transform("nunique").to_numpy()
    conflict = n_labels > 1
    stats["conflicting_label_rows_removed"] = int(conflict.sum())
    df = df.loc[~conflict].reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df, stats


def add_targets(df: pd.DataFrame, family_map: dict[str, str]) -> pd.DataFrame:
    labels = df[LABEL_COL].astype(str)
    unknown = sorted(set(labels.unique()) - set(family_map))
    if unknown:
        raise ValueError(f"Labels missing from family_map: {unknown}")
    df[FAMILY_COL] = labels.map(family_map).astype("category")
    df[BINARY_COL] = (labels != "BENIGN").astype(np.int8)
    return df


def split_train_test(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split on the attack family so every family appears in both parts."""
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=df[FAMILY_COL].to_numpy())
    return df.iloc[np.sort(tr)].reset_index(drop=True), df.iloc[np.sort(te)].reset_index(drop=True)


def constant_features(train: pd.DataFrame) -> list[str]:
    """Features with a single value in the training split (no information for any model)."""
    feats = feature_columns(train)
    nun = train[feats].nunique(dropna=False)
    return nun[nun <= 1].index.tolist()


def stratified_sample(df: pd.DataFrame, by: str, fraction: float, keep_all_below: int, seed: int) -> pd.DataFrame:
    """Sample `fraction` of each class, but keep every row of classes smaller than `keep_all_below`."""
    parts = []
    rng = np.random.default_rng(seed)
    for _, grp in df.groupby(by, observed=True, sort=True):
        if len(grp) < keep_all_below:
            parts.append(grp.index.to_numpy())
        else:
            n = max(keep_all_below, int(round(len(grp) * fraction)))
            parts.append(rng.choice(grp.index.to_numpy(), size=n, replace=False))
    idx = np.sort(np.concatenate(parts))
    return df.loc[idx].reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, by: str, n_rows: int, seed: int, min_per_class: int = 5) -> pd.DataFrame:
    """Proportional stratified subset of exactly-ish `n_rows`, with a small floor per class."""
    if n_rows >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    counts = df[by].value_counts()
    alloc = (counts / counts.sum() * n_rows).round().astype(int).clip(lower=min_per_class)
    parts = []
    for cls, n in alloc.items():
        idx = df.index[df[by] == cls].to_numpy()
        parts.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return df.loc[np.sort(np.concatenate(parts))].reset_index(drop=True)


def target_vector(df: pd.DataFrame, task: str) -> np.ndarray:
    if task == "binary":
        return df[BINARY_COL].to_numpy().astype(np.int8)
    if task == "multiclass":
        return df[FAMILY_COL].astype(str).to_numpy()
    raise ValueError(f"Unknown task: {task}")


def feature_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.ascontiguousarray(df[features].to_numpy(dtype=np.float32))


def file_md5(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
