"""Stage 1: verify, ingest, clean, de-duplicate and store CIC-IDS2017 with two split protocols.

Order of operations (chosen to prevent leakage):
1. Verify both official archives (MachineLearningCSV, GeneratedLabelledFlows) by MD5.
2. Parse each MachineLearningCSV file at float64 (the published values) and attach the
   timestamp and IP addresses of the same row from GeneratedLabelledFlows.
3. Drop rows with NaN/inf (a label-independent rule).
4. Order all rows by time and de-duplicate on the float64 values (first copy in time wins),
   then remove feature vectors that occur with two labels. The same counts are also
   computed on float32 values and with the destination port kept, for comparison.
5. Cast features to float32 and store the clean table with a time-ordered split flag.
   The random split is drawn per seed by the experiment stage. Constant features are found
   on a training split only.

Outputs
  data/processed/clean.parquet        clean flows, identifiers and the TemporalTest flag
  data/processed/clean_port.parquet   the same, de-duplicated with Destination Port kept (ablation)
  data/processed/train|test|train_sample.parquet   random split, first seed (benchmarks)
  data/processed/features.json
  results/metrics/data_summary.json, results/tables/class_distribution.csv
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd

from ids_research import data as D
from ids_research.config import get_logger, load_config, save_json, set_seed
from ids_research.profiling import measure, system_info

log = get_logger("prepare_data")
PORT = "Destination Port"


def check_md5(zip_path, md5_path, summary: dict, name: str) -> None:
    expected = md5_path.read_text().split()[0].lower()
    actual = D.file_md5(zip_path)
    summary[f"{name}_md5_ok"] = expected == actual
    log.info("MD5 %s: %s", name, "OK" if expected == actual else "MISMATCH")
    if expected != actual:
        raise SystemExit(f"{zip_path.name} does not match the official MD5 checksum")


def main() -> None:
    cfg = load_config()
    P = cfg["paths"]
    seed = cfg["experiments"]["seeds"][0]
    set_seed(seed)
    save_json(system_info(), P["results_dir"] / "system_info.json")
    summary: dict = {}
    check_md5(P["raw_zip"], P["raw_md5"], summary, "machinelearningcsv")
    check_md5(P["tl_zip"], P["tl_md5"], summary, "generatedlabelledflows")

    drop = [c for c in cfg["data"]["drop_features"] if c != PORT]        # Fwd Header Length.1
    frames, per_file = [], []
    hashes = {k: [] for k in ("f64", "f32", "port")}
    raw_labels = pd.Series(dtype="int64")
    t0 = time.perf_counter()
    with measure() as mon:
        for path in D.list_raw_files(P["raw_dir"]):
            df = D.read_raw_csv(path, dtype=np.float64)
            raw_labels = raw_labels.add(df[D.LABEL_COL].astype(str).value_counts(), fill_value=0)
            ids = D.read_identifiers(path, P["tl_dir"])
            df = pd.concat([df, ids], axis=1)
            df = df.drop(columns=[c for c in drop if c in df.columns])
            n_in = len(df)
            feats_all = [c for c in D.feature_columns(df)]
            bad = ~np.isfinite(df[feats_all].to_numpy()).all(axis=1)
            df = df.loc[~bad].reset_index(drop=True)
            feats = [c for c in feats_all if c != PORT]
            lab = df[D.LABEL_COL]
            hashes["f64"].append(D.full_and_feature_hashes(df[feats], lab))
            hashes["f32"].append(D.full_and_feature_hashes(df[feats].astype(np.float32), lab))
            hashes["port"].append(D.full_and_feature_hashes(df[feats + [PORT]], lab))
            df[feats_all] = df[feats_all].astype(np.float32)
            per_file.append({"file": path.name, "rows_in": n_in, "rows_nan_or_inf": int(bad.sum()),
                             "rows_out": int(len(df))})
            frames.append(df)
            log.info("%s: %d rows kept, %d with NaN/inf removed", path.name, len(df), int(bad.sum()))
        full = pd.concat(frames, ignore_index=True)
        del frames
        gc.collect()
        for col in (D.LABEL_COL, D.DAY_COL, D.SRC_IP, D.DST_IP):
            full[col] = full[col].astype("category")
    summary["ingest"] = {"files": per_file, "seconds": time.perf_counter() - t0, **mon.result.to_dict()}
    summary["rows_raw"] = sum(f["rows_in"] for f in per_file)
    summary["rows_after_validity_filter"] = int(len(full))
    summary["label_counts_raw"] = raw_labels.astype(int).to_dict()
    fam_map = cfg["data"]["family_map"]
    summary["family_counts_raw"] = raw_labels.groupby(raw_labels.index.map(fam_map)).sum().astype(int).to_dict()
    summary["timestamp_range_per_day"] = {
        d: [str(g.min()), str(g.max())] for d, g in full.groupby(D.DAY_COL, observed=True)[D.TIME_COL]}

    # 4. time order, then de-duplicate (first copy in time wins)
    order = np.lexsort((np.arange(len(full)), full[D.TIME_COL].to_numpy()))
    full = full.iloc[order].reset_index(drop=True)
    H = {k: tuple(np.concatenate([h[i] for h in v])[order] for i in (0, 1)) for k, v in hashes.items()}
    del hashes
    masks, dd = {}, {}
    for k in ("f64", "f32", "port"):
        masks[k], dd[k] = D.dedup_mask(*H[k])
    del H
    fam_all = full[D.LABEL_COL].astype(str).map(fam_map)
    for k in masks:
        dd[k]["family_counts"] = fam_all[masks[k]].value_counts().to_dict()
    # rows that only float64 keeps apart: duplicates once values are rounded to float32
    dd["f32_merges_only"] = int((masks["f64"] & ~masks["f32"]).sum())
    summary["deduplication"] = dd["f64"]
    summary["deduplication_variants"] = {"float32": dd["f32"], "with_destination_port": dd["port"],
                                         "rows_merged_by_float32_only": dd["f32_merges_only"]}
    log.info("Dedup float64 %s | float32 %s | with port %s", dd["f64"]["rows_out"], dd["f32"]["rows_out"],
             dd["port"]["rows_out"])

    port_df = full.loc[masks["port"]].reset_index(drop=True)
    full = full.loc[masks["f64"]].drop(columns=[PORT]).reset_index(drop=True)
    del masks
    gc.collect()
    full = D.add_targets(full, fam_map)
    port_df = D.add_targets(port_df, fam_map)
    summary["label_counts_clean"] = full[D.LABEL_COL].astype(str).value_counts().to_dict()
    summary["family_counts_clean"] = full[D.FAMILY_COL].astype(str).value_counts().to_dict()

    # 5a. time-ordered split flag (the random split is drawn per seed later)
    test_size = cfg["data"]["test_size"]
    full["TemporalTest"] = D.temporal_split(full, test_size)
    port_df["TemporalTest"] = D.temporal_split(port_df, test_size)

    # hosts per family: why a host-grouped split is not usable on this testbed
    att = full[full[D.FAMILY_COL] != "Benign"]
    summary["hosts_per_family"] = {
        f: {"src_ips": int(g[D.SRC_IP].nunique()), "dst_ips": int(g[D.DST_IP].nunique()),
            "top_pair_share": float(g.groupby([D.SRC_IP, D.DST_IP], observed=True).size().max() / len(g))}
        for f, g in att.groupby(D.FAMILY_COL, observed=True)}

    # 5b. features: constant ones found on the training part of each protocol
    tr_rand, te_rand = D.split_train_test(full, test_size, seed)
    const_r = D.constant_features(tr_rand)
    const_t = D.constant_features(full[~full["TemporalTest"]])
    const = sorted(set(const_r) | set(const_t))
    features = [c for c in D.feature_columns(full) if c not in const]
    summary["constant_features_dropped"] = const
    summary["constant_features_random_vs_temporal_equal"] = sorted(const_r) == sorted(const_t)
    summary["n_features"] = len(features)

    keep_cols = features + D.META_COLS + [D.TIME_COL, D.SRC_IP, D.DST_IP, "TemporalTest"]
    out = P["processed_dir"]
    full[keep_cols].to_parquet(out / "clean.parquet", compression="zstd", index=False)
    port_df[features + [PORT] + D.META_COLS + ["TemporalTest"]].to_parquet(
        out / "clean_port.parquet", compression="zstd", index=False)
    del port_df
    gc.collect()

    ts_cfg = cfg["data"]["train_sample"]
    sample = D.stratified_sample(tr_rand, D.FAMILY_COL, ts_cfg["fraction"], ts_cfg["keep_all_below"], seed)
    cols = features + D.META_COLS
    for name, frame in (("train", tr_rand), ("test", te_rand), ("train_sample", sample)):
        frame[cols].to_parquet(out / f"{name}.parquet", compression="zstd", index=False)
    save_json({"features": features, "dropped_constant": const,
               "dropped_configured": cfg["data"]["drop_features"]}, out / "features.json")

    tmp_tr = full[~full["TemporalTest"]]
    tmp_te = full[full["TemporalTest"]]
    tmp_sample = D.stratified_sample(tmp_tr.reset_index(drop=True), D.FAMILY_COL, ts_cfg["fraction"],
                                     ts_cfg["keep_all_below"], seed)
    vc = lambda f: f[D.FAMILY_COL].astype(str).value_counts()  # noqa: E731
    dist = pd.DataFrame({
        "raw": pd.Series(summary["family_counts_raw"]),
        "unique_float32": pd.Series(dd["f32"]["family_counts"]),
        "unique_with_port": pd.Series(dd["port"]["family_counts"]),
        "unique": vc(full), "train": vc(tr_rand), "train_sample": vc(sample), "test": vc(te_rand),
        "train_temporal": vc(tmp_tr), "train_sample_temporal": vc(tmp_sample), "test_temporal": vc(tmp_te),
    }).fillna(0).astype(int).sort_values("unique", ascending=False)
    dist.index.name = "family"
    dist.to_csv(P["tables_dir"] / "class_distribution.csv")

    # time gap between the two sides of the temporal split, per family
    gap = {}
    for f, g in full.groupby(D.FAMILY_COL, observed=True):
        tr_t, te_t = g.loc[~g["TemporalTest"], D.TIME_COL], g.loc[g["TemporalTest"], D.TIME_COL]
        if len(te_t):
            gap[f] = {"train_last": str(tr_t.max()), "test_first": str(te_t.min()), "test_last": str(te_t.max())}
    summary["temporal_split_times"] = gap
    summary.update({"rows_clean": len(full), "rows_train": len(tr_rand), "rows_test": len(te_rand),
                    "rows_train_sample": len(sample), "rows_train_temporal": len(tmp_tr),
                    "rows_test_temporal": len(tmp_te), "rows_train_sample_temporal": len(tmp_sample),
                    "attack_share_test": float(te_rand[D.BINARY_COL].mean()),
                    "attack_share_test_temporal": float(tmp_te[D.BINARY_COL].mean())})
    save_json(summary, P["results_dir"] / "metrics" / "data_summary.json")
    log.info("clean %d | random train %d test %d | temporal train %d test %d", len(full), len(tr_rand),
             len(te_rand), len(tmp_tr), len(tmp_te))
    print(dist)


if __name__ == "__main__":
    main()
