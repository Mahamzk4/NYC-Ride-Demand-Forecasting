from pathlib import Path

import numpy as np
import pandas as pd


HISTORY_HOURS = 168
VALIDATION_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2025-10-01")
TEST_END = pd.Timestamp("2026-01-01")  # Exclusive.
DST_HOURS = pd.DatetimeIndex([
    "2024-03-10 02:00",
    "2024-11-03 01:00",
    "2025-03-09 02:00",
    "2025-11-02 01:00",
])
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class DemandDataset:
    """Index shared hourly arrays on demand and expose each example's target time."""

    def __init__(self, features, counts, hours, target_rows, *, raw_lookback=None):
        self._features = features
        self._counts = counts
        self._hours = hours
        self._target_rows = target_rows
        self._lookback = HISTORY_HOURS if raw_lookback is None else raw_lookback
        self._history = features if raw_lookback is None else counts
        self.target_timestamps = hours[target_rows]

    def __len__(self):
        return len(self._target_rows)

    def __getitem__(self, index):
        target = self._target_rows[index]
        # exclude the target hour so we only use past demand
        history = self._history[target - self._lookback:target]
        return history, self._features[target, -4:], self._counts[target]

    @property
    def targets(self):
        """Return raw target counts in timestamp and zone order."""
        return self._counts[self._target_rows]

    def with_raw_history(self, lookback):
        """Reuse eligible targets and slice unscaled histories on demand."""
        if lookback < 1:
            raise ValueError("lookback must be positive")
        # Keep the loader's DST target policy. Only insufficient context trims targets.
        rows = self._target_rows[self._target_rows >= lookback]
        return DemandDataset(self._features, self._counts, self._hours, rows, raw_lookback=lookback)


def calendar_features(hours: pd.DatetimeIndex) -> np.ndarray:
    """Encode hour and weekday as sine/cosine pairs, with Monday as day zero."""
    hour_angle = 2 * np.pi * hours.hour.to_numpy() / 24
    weekday_angle = 2 * np.pi * hours.day_of_week.to_numpy() / 7
    return np.column_stack((
        np.sin(hour_angle), np.cos(hour_angle),
        np.sin(weekday_angle), np.cos(weekday_angle),
    )).astype(np.float32)


def eligible_targets(hours: pd.DatetimeIndex) -> np.ndarray:
    eligible = np.ones(len(hours), dtype=bool)
    eligible[:HISTORY_HOURS] = False
    # exclude each DST hour and any target whose history includes that hour
    for row in np.flatnonzero(hours.isin(DST_HOURS)):
        eligible[row:row + HISTORY_HOURS + 1] = False
    return eligible


def load_datasets(
    matrix_path: str | Path = DATA_DIR / "hourly_zone_matrix_clean.csv",
    zone_ids_path: str | Path = DATA_DIR / "zone_ids.csv",
):
    """Return (datasets, zone_ids, mean, scale) in manifest order.

    Datasets are keyed by 'train', 'validation', and 'test'. Treat their array
    views as read-only. Mean and scale describe the historical demand inputs.
    """
    manifest = pd.read_csv(zone_ids_path)
    zone_ids = np.arange(1, 264)
    if (manifest.columns.tolist() != ["zone_id"]
            or not np.array_equal(manifest["zone_id"].to_numpy(), zone_ids)):
        raise ValueError("Expected zone_ids.csv to list zone IDs 1 through 263 in order")

    matrix = pd.read_csv(matrix_path)
    if matrix.columns.tolist() != ["hour", *map(str, zone_ids)]:
        raise ValueError("Expected an hour column followed by demand columns in zone manifest order")

    hours = pd.DatetimeIndex(pd.to_datetime(matrix["hour"], format="%Y-%m-%d %H:%M:%S"))
    if (hours.empty or hours.hasnans or hours.tz is not None
            or hours[0] != hours[0].floor("h")
            or not hours.equals(pd.date_range(hours[0], hours[-1], freq="h"))):
        raise ValueError("Expected consecutive, timezone-naive timestamps on the hour")

    counts = matrix.iloc[:, 1:].to_numpy(dtype=np.float64)
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or (counts != np.floor(counts)).any()):
        raise ValueError("Expected finite, nonnegative integer demand counts")

    # use only training-period demand to calculate normalization statistics
    # omit the flagged DST hours from those statistics
    dst_affected = hours.isin(DST_HOURS)
    before_validation = hours < VALIDATION_START
    training_counts = counts[before_validation & ~dst_affected]
    if len(training_counts) == 0:
        raise ValueError("Need valid training-period observations to fit normalization")
    mean = training_counts.mean(axis=0)
    scale = training_counts.std(axis=0)
    # avoid division by zero for zones with constant demand
    scale[scale == 0] = 1
    normalized = ((counts - mean) / scale).astype(np.float32)
    features = np.column_stack((normalized, calendar_features(hours)))
    counts = counts.astype(np.float32)

    eligible = eligible_targets(hours)

    split_masks = {
        "train": before_validation,
        "validation": (hours >= VALIDATION_START) & (hours < TEST_START),
        "test": (hours >= TEST_START) & (hours < TEST_END),
    }
    datasets = {
        name: DemandDataset(features, counts, hours, np.flatnonzero(eligible & mask))
        for name, mask in split_masks.items()
    }
    return datasets, zone_ids, mean, scale
