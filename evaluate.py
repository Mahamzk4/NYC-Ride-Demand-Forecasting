
"""Score saved forecasts or run inference with the four frozen models."""

import argparse
import io
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import evaluate
from models.lstm import RideDemandLSTM
from preprocessing.create_sequences import (
    HISTORY_HOURS, TEST_END, TEST_START, VALIDATION_START, eligible_targets, load_datasets,
)
from train_baselines import HistoricalAverageBaseline, PerZoneLinearRegression, SeasonalNaiveBaseline, predict


MODELS = ("seasonal_naive", "historical_average_4w", "linear_regression", "lstm_epoch_100")


def check_archive(data, split):
    """Check the exact split timestamps, zone order, and array shapes."""
    start, end = (VALIDATION_START, TEST_START) if split == "validation" else (TEST_START, TEST_END)

    # include preceding hours to check the history of the first target
    nominal = pd.date_range(start - pd.Timedelta(hours=HISTORY_HOURS), end, freq="h", inclusive="left")
    hours = nominal[eligible_targets(nominal)]
    if not pd.DatetimeIndex(data["timestamps"]).equals(hours):
        raise ValueError(f"Expected the exact eligible {split} timestamps in order")
    if not np.array_equal(data["zone_ids"], np.arange(1, 264)):
        raise ValueError("Expected zone IDs 1 through 263 in ascending order")
    for name in ("observed", *MODELS):
        values = data[name]
        if values.shape != (len(hours), 263) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must contain finite nonnegative values for every eligible zone-hour")
    if not np.equal(data["observed"], np.floor(data["observed"])).all():
        raise ValueError("Observed labels must be raw integer ride counts")
    return hours


def load_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in ("timestamps", "zone_ids", "observed", *MODELS)}


def load_frozen(lstm_path, regression_path):
    """Restore the selected checkpoints in inference mode."""
    lstm, regression = (torch.load(path, map_location="cpu", weights_only=True)
                        for path in (lstm_path, regression_path))
    if lstm["best_epoch"] != 100 or lstm["model_kwargs"] != {"hidden_size": 64, "dropout": 0.1}:
        raise ValueError("Expected the frozen epoch-100 LSTM configuration")
    if regression["best_epoch"] != 28 or regression["model_kwargs"] != {
        "num_zones": 263, "history_length": 336, "calendar_features": 4,
    }:
        raise ValueError("Expected the frozen epoch-28 regression configuration")
    recurrent = RideDemandLSTM(**lstm["model_kwargs"]).eval()
    linear = PerZoneLinearRegression(**regression["model_kwargs"]).eval()
    recurrent.load_state_dict(lstm["model_state_dict"])
    linear.load_state_dict(regression["model_state_dict"])
    return recurrent, linear, lstm, regression


def frozen_predictions(matrix, zone_ids, lstm_path, regression_path, split):
    recurrent, linear, lstm, regression = load_frozen(lstm_path, regression_path)

    # exclude test-period rows when evaluating validation forecasts
    if split == "validation":
        with matrix.open(encoding="utf-8") as source:
            header, first = next(source), next(source)
            start = pd.Timestamp(first.split(",", 1)[0])
            hours = int((TEST_START - start) / pd.Timedelta(hours=1))
            matrix = io.StringIO(header + first + "".join(islice(source, hours - 1)))
    splits, zones, mean, scale = load_datasets(matrix, zone_ids)
    if split == "validation" and len(splits["test"]):
        raise ValueError("Validation input contains test targets")

    # verify that checkpoints match the current dataset and normalization
    if lstm["zone_ids"] != zones.tolist() or regression["zone_ids"] != zones.tolist():
        raise ValueError("Checkpoint zone order differs from the manifest")
    np.testing.assert_allclose(lstm["normalization"]["mean"], mean, rtol=1e-12)
    np.testing.assert_allclose(lstm["normalization"]["scale"], scale, rtol=1e-12)
    expected_scale = torch.from_numpy(splits["train"].with_raw_history(336).targets).mean(dim=0).clamp_min(1)
    torch.testing.assert_close(linear.scale, expected_scale, rtol=1e-6, atol=1e-6)

    dataset = splits[split]
    result = {"timestamps": dataset.target_timestamps.to_numpy(), "zone_ids": zones, "observed": dataset.targets}
    for name, model, lookback in (
        ("seasonal_naive", SeasonalNaiveBaseline(168), 168),
        ("historical_average_4w", HistoricalAverageBaseline(168, 4), 672),
        ("linear_regression", linear, 336),
    ):
        view = dataset.with_raw_history(lookback)
        if (
            not view.target_timestamps.equals(dataset.target_timestamps)
            or not np.array_equal(view.targets, result["observed"])
        ):
            raise ValueError(f"{name} view does not align with the common targets")
        result[name] = predict(model, view).numpy()
    with torch.inference_mode():
        result["lstm_epoch_100"] = torch.cat([
            recurrent(history, calendar) for history, calendar, _ in DataLoader(dataset, batch_size=64)
        ]).numpy()
    return result


def score(prediction, observed):
    errors = prediction - observed
    metrics = evaluate(prediction, observed)

    # wape is undefined when the total observed demand is zero
    if observed.sum().item() == 0:
        metrics["wape"] = None
    return {**metrics, "mse": errors.square().mean().item(), "bias": errors.mean().item(), "n": observed.numel()}


def write_metrics(data, split, output_dir, save_predictions=False):
    hours = check_archive(data, split)
    observed = torch.as_tensor(data["observed"], dtype=torch.float64)

    # evaluate demand ranges, peak hours, and individual high-demand zones
    masks = {
        "demand_0_24": observed < 25, "demand_25_229": (observed >= 25) & (observed < 230),
        "demand_230_plus": observed >= 230, "demand_500_plus": observed >= 500,
        "peak_17_through_23": hours.hour.isin(range(17, 24)),
        "zone_138": (slice(None), 137), "zone_132": (slice(None), 131),
    }
    overall, groups, zones, hourly = [], [], [], []
    for name in MODELS:
        prediction = torch.as_tensor(data[name], dtype=torch.float64)
        overall.append({"model": name, **score(prediction, observed)})
        groups.extend({"model": name, "group": group, **score(prediction[m], observed[m])}
                      for group, m in masks.items() if observed[m].numel())
        zones.extend({"model": name, "zone_id": zone, **score(prediction[:, i], observed[:, i])}
                     for i, zone in enumerate(data["zone_ids"]))
        hourly.extend({"model": name, "hour_local": hour, **score(prediction[hours.hour == hour], observed[hours.hour == hour])}
                      for hour in range(24))
    ranking = pd.DataFrame(overall).sort_values("mae")
    for metric in ("mae", "rmse"):
        ranking[f"{metric}_rank"] = ranking[metric].rank(method="min").astype(int)
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("comparison", ranking), ("group_metrics", groups), ("zone_metrics", zones), ("hour_metrics", hourly)):
        pd.DataFrame(rows).to_csv(output_dir / f"{name}.csv", index=False, mode="x")
    if save_predictions:
        with (output_dir / "predictions.npz").open("xb") as file:
            np.savez_compressed(file, **data)
    return ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    saved = modes.add_parser("saved", help="Score an existing NPZ without running models")
    saved.add_argument("--predictions", type=Path, required=True)
    frozen = modes.add_parser("frozen", help="Run inference from fixed checkpoints without fitting")
    for name in ("matrix", "zone-ids", "lstm-checkpoint", "regression-checkpoint"):
        frozen.add_argument(f"--{name}", type=Path, required=True)
    for mode in (saved, frozen):
        mode.add_argument("--split", choices=("validation", "test"), required=True)
        mode.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a fresh directory")
    if args.mode == "saved":
        data = load_predictions(args.predictions)
    else:
        data = frozen_predictions(args.matrix, args.zone_ids, args.lstm_checkpoint, args.regression_checkpoint, args.split)
    print(write_metrics(data, args.split, args.output_dir, save_predictions=args.mode == "frozen").to_string(index=False))


if __name__ == "__main__":
    main()
