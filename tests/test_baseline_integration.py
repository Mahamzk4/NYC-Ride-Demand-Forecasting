import sys

import numpy as np
import pandas as pd
import pytest
import torch

import train_baselines
from evaluation.metrics import evaluate
from models.baseline.historical_avg import HistoricalAverageBaseline
from models.baseline.linear_regression import PerZoneLinearRegression
from models.baseline.seasonal_naive import SeasonalNaiveBaseline
from preprocessing.create_sequences import (
    DATA_DIR, DST_HOURS, TEST_END, TEST_START, VALIDATION_START,
    DemandDataset, calendar_features, load_datasets,
)


def synthetic_dataset(counts, rows):
    hours = pd.date_range("2025-06-01", periods=len(counts), freq="h")
    features = np.column_stack((counts / 10, calendar_features(hours)))
    return DemandDataset(features, counts, hours, np.array(rows))


def test_models_use_raw_past_without_target_leakage():
    counts = np.add.outer(np.arange(674), np.arange(263)).astype(np.float32)
    changed = counts.copy()
    changed[672:] += 10000
    models = ((SeasonalNaiveBaseline(), 168, counts[672 - 168]),
              (HistoricalAverageBaseline(), 672, counts[672 - np.arange(1, 5) * 168].mean(axis=0)))
    regression = PerZoneLinearRegression(263)
    with torch.no_grad():
        regression.history_weight[:, -1] = 1
    models += ((regression, 336, counts[671]),)

    for model, lookback, expected in models:
        data = synthetic_dataset(counts, [672]).with_raw_history(lookback)
        future_changed = synthetic_dataset(changed, [672]).with_raw_history(lookback)
        history, calendar, target = data[0]
        assert history.shape == (lookback, 263) and calendar.shape == (4,)
        np.testing.assert_array_equal(history[0], counts[672 - lookback])
        np.testing.assert_array_equal(history[-1], counts[671])
        np.testing.assert_array_equal(target, counts[672])
        assert not np.array_equal(data.targets, future_changed.targets)
        predictions = train_baselines.predict(model, data)
        assert predictions.shape == (1, 263)
        assert torch.isfinite(predictions).all() and (predictions >= 0).all()
        torch.testing.assert_close(predictions[0], torch.from_numpy(expected))
        torch.testing.assert_close(predictions, train_baselines.predict(model, future_changed))


def test_real_evaluation_contract():
    matrix_path = DATA_DIR / "hourly_zone_matrix_clean.csv"
    if not matrix_path.is_file() or not (DATA_DIR / "zone_ids.csv").is_file():
        pytest.skip("Local cleaned CSVs are needed for the evaluation alignment check")
    datasets, zones, _, _ = load_datasets()
    np.testing.assert_array_equal(zones, np.arange(1, 264))
    validation_hours = pd.date_range(VALIDATION_START, TEST_START, freq="h", inclusive="left")
    nominal_test = pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left")
    affected = DST_HOURS[DST_HOURS.isin(nominal_test)][0]
    test_hours = nominal_test.difference(pd.date_range(affected, periods=169, freq="h"))
    hours_to_test = int((TEST_START - pd.Timestamp("2024-01-01")) / pd.Timedelta(hours=1))
    matrix = pd.read_csv(matrix_path, index_col="hour", parse_dates=["hour"], nrows=hours_to_test)

    for lookback in (168, 336, 504, 672):
        validation = datasets["validation"].with_raw_history(lookback)
        test = datasets["test"].with_raw_history(lookback)
        assert validation.target_timestamps.equals(validation_hours)
        np.testing.assert_array_equal(validation.targets, matrix.loc[validation_hours].to_numpy())
        assert validation.targets.shape == (2208, 263)
        assert test.target_timestamps.equals(test_hours)
        assert len(test) == 2039
        train = datasets["train"].with_raw_history(lookback)
        assert len(train) == 12453 - (lookback - 168)
        for hour in DST_HOURS:
            assert train.target_timestamps.intersection(pd.date_range(hour, periods=169, freq="h")).empty


def test_regression_fits_train_scale_and_default_runner_never_requests_test(tmp_path, monkeypatch):
    counts = np.add.outer(np.arange(676), np.arange(263)).astype(np.float32)
    train = synthetic_dataset(counts, [672, 673])
    validation = synthetic_dataset(counts, [674, 675])
    monkeypatch.setattr(train_baselines, "load_datasets", lambda: (
        {"train": train, "validation": validation}, np.arange(1, 264), None, None,
    ))
    monkeypatch.setattr(train_baselines, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_baselines.py"])
    fit = PerZoneLinearRegression.fit

    def small_fit(model, training, *, validation):
        assert len(training) == 2 and len(validation) == 2
        fit(model, training, validation=validation, epochs=1, batch_size=2)
        torch.testing.assert_close(model.scale, torch.from_numpy(train.targets).mean(dim=0))

    monkeypatch.setattr(PerZoneLinearRegression, "fit", small_fit)
    train_baselines.main()
    results = pd.read_csv(tmp_path / "metrics.csv")
    assert set(results["split"]) == {"train", "val"} and len(results) == 6
    assert np.isfinite(results[["mae", "rmse", "wape"]]).all().all()


def test_metrics_use_raw_errors_over_every_zone_hour():
    result = evaluate(torch.tensor([[1., 0.], [7., 3.]]), torch.tensor([[1., 2.], [3., 3.]]))
    assert result == pytest.approx({"mae": 1.5, "rmse": np.sqrt(5), "wape": 2/3})
