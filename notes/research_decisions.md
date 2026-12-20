# Research decisions log

Short record of each methodological choice and the reason for it, so that each can be
defended in front of the committee.

## Data acquisition (2026-12-08)
- Source: official UNB/CIC download server (registration form at
  http://cicresearch.ca/CICDataset/CIC-IDS-2017/, file `CSVs/MachineLearningCSV.zip`, 235,102,953 bytes).
- MD5 `4f83860afbf29cac8163854095bf6cf7` matches the official `MachineLearningCSV.md5`.
- 8 CSV files, 2,830,743 flow records, 78 features + label; identical column layout in all files.

## Cleaning
- Header whitespace stripped; cp1252 dash in "Web Attack – …" labels normalised to "-".
- `Fwd Header Length.1` is a byte-for-byte duplicate column: dropped.
- `Destination Port` dropped: it identifies services of the 2017 testbed rather than flow
  behaviour, so a model that uses it learns the lab layout (spurious correlation, Arp et al. 2022).
- Rows with NaN or ±inf (in `Flow Bytes/s`, `Flow Packets/s`, zero-duration flows) removed: 2,867 rows.
  The rule does not look at the label, so it cannot bias class balance by construction.
- Exact duplicates (features + label) removed BEFORE splitting: 628,872 rows. Without this,
  identical flows appear in both train and test and inflate scores.
  Once the port is dropped, PortScan flows collapse from 158,930 to 1,850 unique vectors: the
  scan produces near-identical one-packet probes that differ only in the destination port.
- 618 rows whose feature vector appears with two different labels removed (cannot be learned).
- 8 features are constant on the training split (bulk-rate counters, some flags): dropped (68 remain).

## Split and sampling
- Stratified 70/30 split on attack family, seed 42.
- Models are trained on a stratified sample of the training split (25 % of each family,
  all rows of families with < 20,000 rows): 392,376 rows. Reason: 16 GB laptop with about 3 GB free
  memory, and the learning curve (results/metrics/learning_curve.csv) shows where macro-F1 levels off.
- Test set is never sampled: all 659,516 held-out flows are scored.

## Tasks and models
- Binary (benign vs attack) and 9-family multiclass.
- LR (signed log1p + standardisation, class_weight=balanced), DT, RF (100 trees), HistGB (200 iter).
- Class imbalance: macro metrics, balanced accuracy, MCC, per-class report; ablation of
  class_weight none vs balanced for LR, DT, RF.
- Uncertainty: 200-resample percentile bootstrap CI on the test set.

## Architecture benchmarks
- Fixed training workload: 100,000-row stratified subset, 3 repeats per thread count.
- psutil sampler at 100 ms: process+children CPU time, RSS, system CPU %, frequency.
- Amdahl's law fitted to measured speedups (p ≤ 4 physical cores, and p ≤ 8 logical).
- Laptop caveats: turbo frequency drops as more cores are active; background processes present;
  timings were taken on AC power (recorded in system_info).
