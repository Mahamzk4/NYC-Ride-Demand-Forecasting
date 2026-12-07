# NYC Ride Demand Forecasting

**CSC413 — Neural Networks and Deep Learning | University of Toronto**

**Team:** Arpit Kumar, Rayyan Mohammad Shaikh, Maham Siddiqui

## Overview

This project predicts next-hour Uber and Lyft ride demand across 263 New York City taxi zones using a two-layer LSTM network. We compare its performance against seasonal naive forecasting, historical averaging, and per-zone linear regression.

## Dataset

We use NYC Taxi and Limousine Commission (TLC) High Volume For-Hire Vehicle trip records from January 2024 to December 2025, containing approximately **483 million rides**.

Recorded trips are grouped by request hour and pickup zone. The table shows eligible targets after excluding the flagged daylight saving time (DST) hours and targets whose prior 168-hour history includes one of them.

| Split | Period | Samples |
|---|---|---:|
| Training | Before July 2025 | 12,453 |
| Validation | July–September 2025 | 2,208 |
| Test | October–December 2025 | 2,039 |

Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

## Models

- **LSTM:** Two layers, 64 hidden units, 0.1 dropout, 168-hour input history, and 136,675 trainable parameters.
- **Seasonal naive:** Uses demand from the same hour one week earlier.
- **Historical average:** Averages demand from the same hour over the previous four weeks.
- **Linear regression:** Uses 336 hours of zone-specific demand and calendar features.

## Results

Test performance across 536,257 zone-hour predictions:

| Model | MAE | RMSE |
|---|---:|---:|
| Linear regression | **13.83** | **25.09** |
| LSTM | 17.39 | 38.30 |
| Historical average | 18.62 | 40.77 |
| Seasonal naive | 21.66 | 46.74 |

The LSTM outperformed both seasonal baselines, but linear regression achieved the lowest error. The LSTM also struggled with unusually high-demand observations.

## Setup and Usage

Use an isolated Python environment. The reference run used Python 3.14.3 and PyTorch 2.14.1+cpu.

```bash
python -m pip install -r requirements.txt
```

The training pipeline expects these files inside `data/`:

```text
data/
├── hourly_zone_matrix_clean.csv
└── zone_ids.csv
```

The archived LSTM run trained to epoch 75 and resumed from its training checkpoint at epoch 76. To use the same training configuration and continuation workflow, run these commands from the repository root with fresh output paths:

```bash
python train.py --max-epochs 75 --save-epoch 50 --output-dir outputs/lstm_75
python train.py --resume-from outputs/lstm_75/checkpoints/last.pt --max-epochs 100 --output-dir outputs/lstm_100
```

Use `last.pt` for continuation. It preserves the optimizer, random number generator, shuffle, and history state. Exact replay depends on the runtime and data. Use the archived predictions to reproduce the reported evaluation.

Fit the baseline models and score training and validation. Use a fresh working copy if you need to preserve an existing `results/baselines/metrics.csv`.

```bash
python train_baselines.py
```

Reproduce the test metrics from saved predictions. After obtaining the bundle, extract it under `artifacts/` using the paths in [ARTIFACTS.json](ARTIFACTS.json).

```bash
python evaluate.py saved --predictions artifacts/test/test_predictions.npz --split test --output-dir outputs/replayed_test
```

Run tests:

```bash
python -m pytest -q
```

**Artifact access is pending.** The team still needs to provide a verified download link for course staff. The manifest lists the expected sizes and SHA-256 hashes. After verification, copy the two cleaned CSVs from `artifacts/data/` into `data/` for training and tests.

## Project Files

- `preprocessing/` — Data processing and sequence generation
- `models/` — LSTM and baseline implementations
- `evaluation/` — Metrics and visualization utilities
- `train.py` — LSTM training
- `train_baselines.py` — Baseline training
- `evaluate.py` — Model evaluation
- `tests/` — Unit and integration tests

See the final report for detailed methodology, experiments, and limitations.
