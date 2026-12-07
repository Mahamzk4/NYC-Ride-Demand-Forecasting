
import csv
import math
import random
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, Subset, TensorDataset

import train as pipeline
from models.lstm import RideDemandLSTM
from preprocessing.create_sequences import DATA_DIR, load_datasets


CPU = torch.device("cpu")


@pytest.fixture
def training_data():
    return TensorDataset(torch.full((2, 4, 267), 0.3), torch.ones(2, 4), torch.full((2, 263), 2.0))


def test_validation_mse_weights_short_final_batch_and_disables_gradients():
    model = RideDemandLSTM(hidden_size=4)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    modes = []
    model.register_forward_pre_hook(lambda module, _: modes.append((module.training, torch.is_grad_enabled())))

    targets = torch.full((3, 263), math.log(2))
    targets[-1, :200] += 3
    loader = DataLoader(TensorDataset(torch.zeros(3, 4, 267), torch.zeros(3, 4), targets), batch_size=2)
    assert pipeline.run_epoch(model, loader, CPU) == pytest.approx(200 * 3**2 / (3 * 263))
    assert modes == [(False, False), (False, False)]
    for old, parameter in zip(before, model.parameters()):
        torch.testing.assert_close(old, parameter, rtol=0, atol=0)
        assert parameter.grad is None


def test_training_updates_parameters_and_fits_fixed_subset(training_data):
    torch.manual_seed(42)
    model = RideDemandLSTM(hidden_size=4, dropout=0)
    loader = DataLoader(training_data, batch_size=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    initial = pipeline.run_epoch(model, loader, CPU)
    before = [p.detach().clone() for p in model.parameters()]

    pipeline.run_epoch(model, loader, CPU, optimizer)
    assert model.training
    for old, parameter in zip(before, model.parameters()):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
        assert not torch.equal(old, parameter)
    for _ in range(11):
        pipeline.run_epoch(model, loader, CPU, optimizer)
    assert pipeline.run_epoch(model, loader, CPU) < 0.8 * initial


def test_nonfinite_loss_and_gradients_abort(training_data):
    model = RideDemandLSTM(hidden_size=4)
    optimizer = torch.optim.Adam(model.parameters())
    history, calendar, target = training_data.tensors
    bad_loader = DataLoader(TensorDataset(history, calendar, torch.full_like(target, float("inf"))))
    with pytest.raises(FloatingPointError, match="Validation MSE is nonfinite"):
        pipeline.run_epoch(model, bad_loader, CPU)

    model.output.bias.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    before = model.output.bias.detach().clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        pipeline.run_epoch(model, DataLoader(training_data), CPU, optimizer)
    torch.testing.assert_close(model.output.bias, before, rtol=0, atol=0)


def test_early_stopping_checkpoint_reload_and_history(training_data, tmp_path, monkeypatch):
    expected_validation_scores = [3.0, 1.0, 1.0, 2.0]
    validation_scores = iter(expected_validation_scores)
    train_scores, predictions = [], []
    history, calendar, _ = training_data.tensors
    run_epoch = pipeline.run_epoch

    # use fixed validation losses to test early stopping and checkpoint selection
    def controlled_validation(model, loader, device, optimizer=None):
        if optimizer is not None:
            loss = run_epoch(model, loader, device, optimizer)
            train_scores.append(loss)
            return loss
        model.eval()
        with torch.no_grad():
            predictions.append(model(history.to(device), calendar.to(device)).cpu())
        return next(validation_scores)

    monkeypatch.setattr(pipeline, "run_epoch", controlled_validation)
    checkpoint_path = pipeline.train(
        training_data, training_data, np.arange(1, 264), np.zeros(263), np.ones(263),
        output_dir=tmp_path, hidden_size=4, learning_rate=0.02, max_epochs=10, patience=2,
    )
    checkpoint = torch.load(checkpoint_path, map_location=CPU, weights_only=True)
    assert checkpoint["best_epoch"] == 2
    assert checkpoint["best_validation_mse"] == 1.0
    assert checkpoint["seed"] == 42

    assert checkpoint["zone_ids"] == list(range(1, 264))
    assert checkpoint["split"]["history_hours"] == 168
    assert checkpoint["normalization"] == {"mean": [0.0] * 263, "scale": [1.0] * 263}
    restored = RideDemandLSTM(**checkpoint["model_kwargs"]).eval()
    restored.load_state_dict(checkpoint["model_state_dict"])

    with torch.inference_mode():
        restored_predictions = restored(history, calendar)
    torch.testing.assert_close(restored_predictions, predictions[1])
    assert not torch.allclose(restored_predictions, predictions[-1])

    with (tmp_path / "history.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    assert reader.fieldnames == ["epoch", "train_mse", "validation_mse"]
    assert [int(row["epoch"]) for row in rows] == [1, 2, 3, 4]
    assert [float(row["train_mse"]) for row in rows] == train_scores
    assert [float(row["validation_mse"]) for row in rows] == expected_validation_scores


def test_real_smoke_through_entry_point(tmp_path, monkeypatch):
    if not all((DATA_DIR / name).is_file() for name in ("hourly_zone_matrix_clean.csv", "zone_ids.csv")):
        pytest.skip("Local cleaned CSVs are needed for the smoke test")

    datasets, zone_ids, mean, scale = load_datasets()
    train_subset = Subset(datasets["train"], range(8))

    validation_subset = Subset(datasets["validation"], range(5))
    monkeypatch.setattr(pipeline, "load_datasets", lambda: (
        {"train": train_subset, "validation": validation_subset}, zone_ids, mean, scale,
    ))
    monkeypatch.setattr(sys, "argv", ["train.py", "--output-dir", str(tmp_path),
                                    "--batch-size", "4", "--max-epochs", "2"])
    rounds = []
    run_epoch = pipeline.run_epoch


    def track_splits(model, loader, device, optimizer=None):
        rounds.append((loader.dataset, optimizer is not None))
        return run_epoch(model, loader, device, optimizer)

    monkeypatch.setattr(pipeline, "run_epoch", track_splits)
    pipeline.main()
    assert rounds == [(train_subset, True), (validation_subset, False)] * 2

    with (tmp_path / "history.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert all(math.isfinite(float(row[key])) for row in rows for key in ("train_mse", "validation_mse"))

    best = min(rows, key=lambda row: float(row["validation_mse"]))
    checkpoint = torch.load(tmp_path / "checkpoints" / "best.pt", map_location=CPU, weights_only=True)

    assert checkpoint["best_epoch"] == int(best["epoch"])
    assert checkpoint["best_validation_mse"] == float(best["validation_mse"])

    model = RideDemandLSTM(**checkpoint["model_kwargs"]).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    val_loader = DataLoader(validation_subset, batch_size=4)
    assert pipeline.run_epoch(model, val_loader, CPU) == pytest.approx(checkpoint["best_validation_mse"])


def test_resume_restores_training_trajectory_and_keeps_original_best(tmp_path, monkeypatch):
    generator = torch.Generator().manual_seed(9)
    samples = TensorDataset(*(torch.rand(shape, generator=generator)
                              for shape in ((5, 4, 267), (5, 4), (5, 263))))
    args = (samples, samples, np.arange(1, 264), np.zeros(263), np.ones(263))
    settings = dict(hidden_size=4, batch_size=2, max_epochs=5, patience=3)
    run_epoch = pipeline.run_epoch
    scores = iter([1.0, 2.0, 3.0, 4.0])
    rng_values = []

    def record_epoch(model, loader, device, optimizer=None):
        if optimizer is None:
            return next(scores)
        rng_values.append((random.random(), np.random.random()))
        return run_epoch(model, loader, device, optimizer)

    monkeypatch.setattr(pipeline, "run_epoch", record_epoch)
    original = tmp_path / "original"
    best = pipeline.train(*args, **settings, output_dir=original, save_epoch=2)
    saved_path = best.with_name("epoch_2.pt")
    saved = torch.load(saved_path, map_location=CPU, weights_only=True)
    assert saved["completed_epoch"] == 2 and saved["best_epoch"] == 1
    assert saved["early_stopping_counter"] == 1
    assert all(state["step"].item() == 6 for state in saved["optimizer_state_dict"]["state"].values())

    scores = iter([3.0, 4.0])
    resumed = tmp_path / "resumed"

    # resume from epoch 2 and compare against the uninterrupted run
    resumed_best = pipeline.train(*args, **settings, output_dir=resumed, resume_from=saved_path)
    assert rng_values[4:] == rng_values[2:4]
    assert (original / "history.csv").read_bytes() == (resumed / "history.csv").read_bytes()
    end_a, end_b = [torch.load(path.with_name("last.pt"), map_location=CPU, weights_only=True)
                    for path in (best, resumed_best)]
    assert end_a["completed_epoch"] == end_b["completed_epoch"] == 4
    torch.testing.assert_close(
        end_a["model_state_dict"], end_b["model_state_dict"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        end_a["optimizer_state_dict"]["state"], end_b["optimizer_state_dict"]["state"], rtol=0, atol=0
    )
    before, after = [torch.load(path, map_location=CPU, weights_only=True) for path in (best, resumed_best)]
    assert before["best_epoch"] == after["best_epoch"] == 1
    torch.testing.assert_close(
        before["model_state_dict"], after["model_state_dict"], rtol=0, atol=0
    )

    with pytest.raises(ValueError, match="training checkpoint"):
        pipeline.train(*args, **settings, output_dir=tmp_path / "invalid", resume_from=best)
