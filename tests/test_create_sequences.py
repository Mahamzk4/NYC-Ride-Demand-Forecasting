import numpy as np
import pandas as pd
import pytest

from preprocessing.create_sequences import DATA_DIR, calendar_features, load_datasets


@pytest.fixture
def csv_fixture(tmp_path):
    zone_ids = list(range(1, 264))
    hours = pd.date_range("2025-06-23", periods=200, freq="h")
    counts = np.zeros((len(hours), len(zone_ids)), dtype=int)
    counts[:, 0] = np.arange(len(hours))
    counts[:, 1] = 7
    counts[192:, :2] += 10_000
    matrix = pd.DataFrame(counts, columns=list(map(str, zone_ids)))
    matrix.insert(0, "hour", hours)
    matrix_path = tmp_path / "matrix.csv"
    manifest_path = tmp_path / "zone_ids.csv"
    matrix.to_csv(matrix_path, index=False)
    pd.DataFrame({"zone_id": zone_ids}).to_csv(manifest_path, index=False)
    return matrix_path, manifest_path


@pytest.fixture(scope="module")
def real_data():
    path = DATA_DIR / "hourly_zone_matrix_clean.csv"
    if not path.is_file() or not (DATA_DIR / "zone_ids.csv").is_file():
        pytest.skip("Local cleaned CSVs are needed for integration tests")
    return load_datasets(), pd.read_csv(path, index_col="hour", parse_dates=["hour"])


def test_calendar_features():
    hours = pd.DatetimeIndex(["2025-06-30 00:00", "2025-06-30 06:00", "2025-06-29 18:00"])
    sunday = -2 * np.pi / 7
    expected = [[0, 1, 0, 1], [1, 0, 0, 1], [-1, 0, np.sin(sunday), np.cos(sunday)]]
    np.testing.assert_allclose(calendar_features(hours), expected, atol=1e-7)


def test_normalization_uses_only_training_rows(csv_fixture):
    datasets, _, mean, scale = load_datasets(*csv_fixture)
    np.testing.assert_allclose(mean[:2], [95.5, 7])
    np.testing.assert_allclose(scale[:2], [np.arange(192).std(), 1])
    np.testing.assert_array_equal(scale[2:], np.ones(261))

    first_validation_history, _, _ = datasets["validation"][0]
    next_validation_history, _, target = datasets["validation"][1]
    np.testing.assert_allclose(first_validation_history[-1, :2], [(191 - mean[0]) / scale[0], 0])
    np.testing.assert_allclose(next_validation_history[-1, :2], [(10_192 - mean[0]) / scale[0], 10_000])
    np.testing.assert_array_equal(target[:2], [10_193, 10_007])
    assert np.isfinite(next_validation_history).all()


@pytest.mark.parametrize("problem, message", [
    ("reordered_zones", "manifest order"),
    ("gap", "consecutive"),
    ("duplicate_hour", "consecutive"),
    ("fractional_count", "integer demand"),
])
def test_rejects_invalid_matrix(csv_fixture, problem, message):
    matrix_path, manifest_path = csv_fixture
    matrix = pd.read_csv(matrix_path)
    if problem == "reordered_zones":
        matrix = matrix[["hour", "2", "1", *matrix.columns[3:]]]
    elif problem == "gap":
        matrix = matrix.drop(index=1)
    elif problem == "duplicate_hour":
        matrix.loc[1, "hour"] = matrix.loc[0, "hour"]
    else:
        matrix["1"] = matrix["1"].astype(float)
        matrix.loc[0, "1"] = 0.5
    matrix.to_csv(matrix_path, index=False)
    with pytest.raises(ValueError, match=message):
        load_datasets(matrix_path, manifest_path)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_real_sample_alignment(real_data, split):
    (datasets, zone_ids, mean, scale), matrix = real_data
    dataset = datasets[split]
    timestamp = dataset.target_timestamps[0]
    history, target_calendar, target = dataset[0]

    assert (history.shape, target_calendar.shape, target.shape) == ((168, 267), (4,), (263,))
    for array in (history, target_calendar, target):
        assert array.dtype == np.float32
        assert np.isfinite(array).all()
    np.testing.assert_array_equal(zone_ids, np.arange(1, 264))
    assert matrix.columns.tolist() == list(map(str, zone_ids))

    expected_hours = pd.date_range(timestamp - pd.Timedelta(hours=168), periods=168, freq="h")
    expected_demand = (matrix.loc[expected_hours].to_numpy() - mean) / scale
    np.testing.assert_allclose(history[:, :263], expected_demand, rtol=1e-6)
    np.testing.assert_array_equal(history[:, 263:], calendar_features(expected_hours))
    np.testing.assert_array_equal(target_calendar, calendar_features(pd.DatetimeIndex([timestamp]))[0])
    np.testing.assert_array_equal(target, matrix.loc[timestamp].to_numpy())
    np.testing.assert_array_equal(history[:, [102, 103]], np.zeros((168, 2)))


def test_real_split_boundaries_and_dst(real_data):
    (datasets, _, mean, scale), matrix = real_data
    flagged = pd.to_datetime([
        "2024-03-10 02:00", "2024-11-03 01:00", "2025-03-09 02:00", "2025-11-02 01:00",
    ])
    split_bounds = {
        "train": ("2024-01-08", "2025-07-01", 12_453),
        "validation": ("2025-07-01", "2025-10-01", 2_208),
        "test": ("2025-10-01", "2026-01-01", 2_039),
    }
    excluded = pd.DatetimeIndex([])
    for hour in flagged:
        excluded = excluded.union(pd.date_range(hour, periods=169, freq="h"))
    all_targets = pd.DatetimeIndex([])
    for split, (start, stop, count) in split_bounds.items():
        targets = datasets[split].target_timestamps
        candidates = pd.date_range(start, stop, freq="h", inclusive="left")
        assert targets.equals(candidates.difference(excluded))
        assert len(targets) == count
        assert all_targets.intersection(targets).empty
        all_targets = all_targets.union(targets)

    training = matrix.loc[(matrix.index < "2025-07-01") & ~matrix.index.isin(flagged)]
    np.testing.assert_allclose(mean, training.mean().to_numpy())
    np.testing.assert_allclose(scale, training.std(ddof=0).replace(0, 1).to_numpy())


def test_torch_dataloader_batches(csv_fixture):
    torch = pytest.importorskip("torch", reason="PyTorch is required to verify DataLoader batching")
    datasets, _, _, _ = load_datasets(*csv_fixture)
    loader = torch.utils.data.DataLoader(datasets["train"], batch_size=2)
    batch = next(iter(loader))
    assert [tuple(t.shape) for t in batch] == [(2, 168, 267), (2, 4), (2, 263)]
    assert all(t.dtype == torch.float32 for t in batch)
