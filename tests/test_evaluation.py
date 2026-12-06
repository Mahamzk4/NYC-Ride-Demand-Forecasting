import numpy as np
import pandas as pd
import pytest
import torch

from evaluate import MODELS, check_archive, load_frozen, write_metrics
from models.baseline.linear_regression import PerZoneLinearRegression
from models.lstm import RideDemandLSTM


@pytest.fixture
def validation_archive():
    timestamps = pd.date_range("2025-07-01", "2025-10-01", freq="h", inclusive="left").to_numpy()
    observed = np.full((len(timestamps), 263), 10, dtype=np.float32)
    observed[:, 102] = 0
    return {"timestamps": timestamps, "zone_ids": np.arange(1, 264), "observed": observed,
            **{name: observed + i for i, name in enumerate(MODELS)}}


def test_saved_metrics_use_raw_counts_and_protect_output(validation_archive, tmp_path):
    output = tmp_path / "scores"
    rows = write_metrics(validation_archive, "validation", output).set_index("model")
    lstm = rows.loc["lstm_epoch_100"]
    assert lstm["mse"] == 9 and lstm["mae"] == lstm["rmse"] == 3
    assert lstm["wape"] == pytest.approx(3 * 263 / (10 * 262))
    assert lstm["n"] == 580704
    zones = pd.read_csv(output / "zone_metrics.csv")
    assert zones.loc[zones.zone_id == 103, "wape"].isna().all()
    assert not (output / "predictions.npz").exists()
    with pytest.raises(FileExistsError):
        write_metrics(validation_archive, "validation", output)


def test_archive_rejects_wrong_split_and_zone_order(validation_archive):
    with pytest.raises(ValueError, match="test timestamps"):
        check_archive(validation_archive, "test")
    validation_archive["zone_ids"] = validation_archive["zone_ids"][::-1]
    with pytest.raises(ValueError, match="zone IDs"):
        check_archive(validation_archive, "validation")


def test_frozen_checkpoints_restore_weights_and_scale(tmp_path, monkeypatch):
    def forbid_fit(*args, **kwargs):
        pytest.fail("Frozen loading must not fit regression")
    monkeypatch.setattr(PerZoneLinearRegression, "fit", forbid_fit)
    paths = [tmp_path / "lstm.pt", tmp_path / "regression.pt"]
    lstm, regression = RideDemandLSTM(), PerZoneLinearRegression(263)
    regression.scale.fill_(7)
    for path, model, epoch, kwargs in (
        (paths[0], lstm, 100, {"hidden_size": 64, "dropout": 0.1}),
        (paths[1], regression, 28, {"num_zones": 263, "history_length": 336, "calendar_features": 4}),
    ):
        torch.save({"best_epoch": epoch, "model_kwargs": kwargs, "model_state_dict": model.state_dict()}, path)
    recurrent, linear, _, _ = load_frozen(*paths)
    assert not recurrent.training and not linear.training
    torch.testing.assert_close(recurrent.output.weight, lstm.output.weight)
    torch.testing.assert_close(linear.scale, regression.scale)
