# Detection quality and multicore cost of ML intrusion detection on CIC-IDS2017

Code, configuration and raw measurements for the paper *Detection Quality and Multicore Cost of
Machine Learning Intrusion Detection on CIC-IDS2017*.

The pipeline trains four classifiers (logistic regression, decision tree, random forest, histogram
gradient boosting) on the CIC-IDS2017 flow data and evaluates them under leakage-aware conditions:
exact de-duplication on the original 64-bit values, a random and a time-ordered split, settings chosen
on validation data, five seeds, paired bootstrap and McNemar tests. It explains the models with grouped
TreeSHAP and measures training, explanation and inference cost on a multicore CPU with controlled runs:
pinned threads, warm-up, turbo boost on and off, a cache-resident workload, passive OpenMP waiting,
memory bandwidth and a forest-size test.

## Layout

| Path | Content |
|---|---|
| `config/config.yaml` | every experiment parameter (seeds, splits, tuning grid, benchmark settings) |
| `src/ids_research/` | library: data handling, models, evaluation and statistics, SHAP, profiling, benchmarks |
| `scripts/01_prepare_data.py` | checksum, parsing, cleaning, de-duplication, random and temporal splits |
| `scripts/02_experiments.py` | validation-based selection, five seeds, paired statistics, port ablation |
| `scripts/03_explain.py` | grouped TreeSHAP, stability across seeds and models, one alert explanation |
| `scripts/04_benchmarks.py` | ingestion, memory bandwidth, training scaling, turbo off, OpenMP waiting, forest size, batch inference |
| `scripts/05_figures.py` | figures |
| `scripts/run_all.py` | runs all stages in order |
| `results/` | metrics, statistics, SHAP outputs, benchmark CSVs, figures, logs, `system_info.json` |
| `results_v1/`, `scripts/*_v1.py` | results and scripts of an earlier version of the study |
| `tests/` | pytest suite (synthetic fixtures for code checks only) |

## Data

The dataset is not included. Download it from the Canadian Institute for Cybersecurity
(https://www.unb.ca/cic/datasets/ids-2017.html): `MachineLearningCSV.zip` and
`GeneratedLabelledFlows.zip` with their `.md5` files. Place them in `data/raw/` and extract them
there; stage 1 verifies the checksums.

## Running

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e .

.venv\Scripts\python scripts\run_all.py      # about 5-6 h on a 4-core laptop; --skip-benchmarks to omit benchmarks
.venv\Scripts\python -m pytest
```

`04_benchmarks.py` lowers the Windows maximum processor state to 99% for the turbo-off runs and
restores it afterwards. Run the benchmarks on mains power with other heavy programs closed.

## Reproducibility

- Seeds 42-46; `requirements-lock.txt` pins every package version.
- `results/system_info.json` records the hardware (Intel Core i7-1065G7, 4 cores / 8 threads, 16 GB).
- Every benchmark configuration has one warm-up run and five timed runs, all stored.
