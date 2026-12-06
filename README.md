# NYC Ride Demand Forecasting

CSC413 project comparing a two-layer LSTM with three baselines for one-hour-ahead Uber/Lyft demand across 263 NYC taxi zones. The target is the count of recorded high-volume for-hire trips by **request hour and recorded pickup zone**. The trip records do not measure requests that never became recorded trips.

## Environment

The reference CPU environment was Python **3.14.3** and PyTorch **2.14.1+cpu** on Windows x64. `requirements.txt` pins the versions used for training, acquisition, tests, and figures. Use an isolated environment. The commands below use PowerShell from the repository root. On macOS or Linux, use the appropriate Python executable and check CPU wheel availability for your platform.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

If PowerShell activation is unavailable, use `.\venv\Scripts\python.exe` in place of `python` after creating the environment. Real-data tests need the two cleaned CSVs below. Some tests perform tiny synthetic or smoke fits. The published evaluation was performed separately.

## Data and artifact access

The study covers **January 2024 through December 2025**, with **17,544 nominal local hours**, **263 zone IDs**, and **483,038,233 recorded trips** in the cleaned matrix.

The fastest way to reproduce the report is to extract the team's authorized artifact bundle as `artifacts/` at the repository root, using the relative paths in [ARTIFACTS.json](ARTIFACTS.json). The bundle is distributed separately from GitHub. The team still needs to provide a stable, permissioned location to the course staff. Ask the team for access if you have the code only.

Verify the extracted files before use:

```powershell
$archive = 'artifacts'
$manifest = Get-Content ARTIFACTS.json -Raw | ConvertFrom-Json
foreach ($entry in $manifest.PSObject.Properties) {
    $path = Join-Path $archive $entry.Name
    if ((Get-Item -LiteralPath $path -ErrorAction Stop).Length -ne $entry.Value.bytes -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $entry.Value.sha256) {
        throw "Artifact mismatch: $path"
    }
}
```

For training and real-data tests, place copies of `hourly_zone_matrix_clean.csv` and `zone_ids.csv` directly under `data/`. The frozen evaluator can instead take explicit paths to the archived files.

### Regenerate the cleaned matrix

1. Run `python -m preprocessing.download_data`. It queries NYC Open Data's 2024 and 2025 High Volume For-Hire Vehicle Trip Records (datasets `bqxa-629f` and `nt46-nv3c`), filters license IDs `HV0003` and `HV0005`, and writes grouped counts by request hour and pickup location to `data/raw/daily/`. `SODA_APP_TOKEN` is optional. The TLC zone lookup is downloaded to `data/raw/` when available.
2. Run `python -m preprocessing.aggregate_hourly`. It requires all daily files and writes `data/hourly_zone_demand_2024_2025.csv`.
3. Run `python -m preprocessing.clean_data`. It filters invalid counts and unknown zone IDs, combines duplicate keys, and zero-fills absent zone-hours. It writes the wide matrix, zone IDs, long-format cleaned counts, summary, and missing-hour report to `data/processed/`. The model matrix columns are ordered by zone IDs **1-263**. Zones 103 and 104 are all zero in the archived data.
4. Copy the two model-ready files from `data/processed/` to `data/` for training or tests. `preprocessing/create_sequences.py` is invoked by the model entry points. It slices histories on demand and fits per-zone standardization for LSTM inputs on the training period only. Targets and baseline histories use raw counts.

Live downloads may change. Run acquisition and cleaning in a fresh data directory or checkout to protect any existing artifacts. Compare the regenerated matrix and manifest to the archived checksums before claiming exact reproduction. Zero-filled cells do not establish whether an upstream count was absent or truly zero.

## Forecasts and splits

| Model | Inputs and selection |
|---|---|
| Seasonal naive | Raw count from 168 hours earlier for each zone. |
| Historical average | Average of corresponding weekly counts. Four weeks was selected from 1-4 weeks by validation MAE. |
| Per-zone linear regression | 336 hours of raw history and four target-hour calendar features. A per-zone scale fitted to training targets is used for scaled MSE. Predictions are returned in counts and clamped at zero. Adam at 0.003, batch size 256, seed 0, cap 100 and patience 10. The fit stopped at epoch 38 and restored epoch 28 by scaled validation MSE. No broader search is documented. |
| LSTM | Two batch-first layers with hidden size 64, inter-layer dropout 0.1, and 136,675 trainable parameters. The final hidden vector and four target-hour calendar features feed a linear projection and Softplus. Frozen checkpoint: epoch 100, selected by validation MSE. |

For a target hour `t`, all demand inputs end at `t-1`. The LSTM takes `(batch, 168, 267)` history (263 standardized demand values plus four hour/weekday sine/cosine features), plus `(batch, 4)` target-hour calendar features. Predictions and raw targets are each `(batch, 263)`.

| Split | Target times (NYC local) | Eligible LSTM windows |
|---|---|---:|
| Train | Before July 1, 2025 | 12,453 |
| Validation | July 1 through September 30, 2025 | 2,208 |
| Test | October 1 through December 31, 2025 | 2,039 |

The shared eligibility rule excludes targets whose hour or prior 168 nominal hours overlap these known DST labels: March 10, 2024 at 02:00, November 3, 2024 at 01:00, March 9, 2025 at 02:00, and November 2, 2025 at 01:00. The final test therefore excludes 169 target hours. Longer baseline lookbacks retain older raw observations outside the shared eligibility span. Their training sample counts can differ with their context requirements. Earlier observed counts, including earlier hours in the same split, are available for rolling one-hour-ahead forecasts. Scalers were fitted on training counts. Validation selected the configurations and checkpoints before the holdout was scored.

## Main entry points

- `preprocessing/` contains acquisition, cleaning, and sequence construction.
- `models/lstm.py` and `models/baseline/` contain the four forecasts.
- `train.py` trains the LSTM and supports epoch-boundary resumption. `train_baselines.py` fits the baseline candidates.
- `evaluate.py` evaluates frozen models or scores saved arrays. `evaluation/metrics.py` provides shared raw-count metrics. `evaluation/plots.py` renders report PDFs.
- `tests/` covers the data contract, model and checkpoint behavior, and evaluation.

### Train or resume the LSTM

The report run used Adam at 0.001, batch size 64, raw-count MSE, gradient clipping at 1.0, patience 5, and seed 42. These commands reproduce the documented 75-epoch and resumed 100-epoch configuration if training is desired. They were not run again for repository packaging.

```powershell
python -m train --max-epochs 75 --save-epoch 50 --output-dir outputs/repro_75
python -m train --resume-from outputs/repro_75/checkpoints/last.pt --max-epochs 100 --output-dir outputs/repro_100
```

`best.pt` is the validation-selected inference checkpoint. `last.pt` and the optional pinned epoch checkpoint also preserve Adam, RNG, shuffle state, and history. Resume in a new output directory with the same data and settings. Exact replay was verified on the reference CPU setup, and may vary on other runtimes.

To fit the baselines for training/validation, run `python -m train_baselines` in a fresh working copy or after preserving any existing `results/baselines/metrics.csv`. That runner writes its metrics at a fixed path and fits regression each time, including when invoked with --test. Use the frozen evaluator to reproduce the report with the archived epoch-28 weights and scale.

### Reproduce saved metrics and figures

With `$archive = 'artifacts'` set, replay published metrics without model inference:

```powershell
python -m evaluate saved --split validation --predictions "$archive/validation/validation_predictions.npz" --output-dir outputs/replay_validation
python -m evaluate saved --split test --predictions "$archive/test/test_predictions.npz" --output-dir outputs/replay_test
python -m evaluation.plots --history "$archive/training/lstm_history.csv" --comparison "$archive/test/test_comparison.csv" --predictions "$archive/test/test_predictions.npz" --examples "$archive/test/examples.csv" --output-dir outputs/report_figures
```

The evaluator checks exact split timestamps and zone ordering. It writes overall, group, per-zone, and per-hour CSVs. WAPE is blank for subsets with zero total observed demand. The plotting command uses the archived examples and the fixed October 6-12 week for zones 138 and 132. Use fresh output directories for both commands.

To check the frozen checkpoints on **validation**, without fitting or reading held-out counts:

```powershell
python -m evaluate frozen --split validation --matrix "$archive/data/hourly_zone_matrix_clean.csv" --zone-ids "$archive/data/zone_ids.csv" --lstm-checkpoint "$archive/checkpoints/lstm_epoch_100.pt" --regression-checkpoint "$archive/checkpoints/linear_regression_epoch_28.pt" --output-dir outputs/frozen_validation
```

The same frozen command accepts `--split test` for an authorized reproduction of the scoring protocol. For report review, prefer replaying the archived test array.

## Published results

Validation uses **580,704** common zone-hours. The frozen holdout uses **536,257**. WAPE is total absolute error divided by total observed rides.

| Model | Validation MAE | Validation RMSE | Validation MSE | Validation WAPE | Test MAE | Test RMSE | Test MSE | Test WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear regression | 11.98 | 21.51 | 462.64 | 11.92% | **13.83** | **25.09** | **629.60** | **12.48%** |
| LSTM, epoch 100 | 15.06 | 32.68 | 1,068.02 | 14.99% | 17.39 | 38.30 | 1,467.20 | 15.70% |
| Historical average, 4 weeks | 14.25 | 28.62 | 819.33 | 14.18% | 18.62 | 40.77 | 1,661.93 | 16.81% |
| Seasonal naive | 16.72 | 34.17 | 1,167.51 | 16.64% | 21.66 | 46.74 | 2,184.80 | 19.55% |

Linear regression led on validation and on the held-out quarter. The LSTM ranked second on test but underpredicted zone-hours with 500+ observed rides by 153.17 on average, compared with 34.17 for regression. Results are limited to one held-out quarter and the recorded-trip target. The wall-clock exports cannot reconstruct individual repeated fall hours. Different lookbacks and scaling objectives also limit attribution of the performance gap to architecture alone.
