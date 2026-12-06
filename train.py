import argparse
import csv
import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from models.lstm import RideDemandLSTM
from preprocessing.create_sequences import (
    DST_HOURS, HISTORY_HOURS, TEST_END, TEST_START, VALIDATION_START, load_datasets,
)


def run_epoch(model, loader, device, optimizer=None):
    """Run one pass and return MSE weighted over every predicted zone-hour."""
    training = optimizer is not None
    model.train(training)
    squared_error = 0.0
    prediction_count = 0

    with torch.set_grad_enabled(training):
        for history, calendar, target in loader:
            history, calendar, target = (tensor.to(device) for tensor in (history, calendar, target))
            if training:
                optimizer.zero_grad(set_to_none=True)

            loss = F.mse_loss(model(history, calendar), target)
            batch_mse = loss.item()
            if not math.isfinite(batch_mse):
                phase = "Training" if training else "Validation"
                raise FloatingPointError(f"{phase} MSE is nonfinite")
            if training:
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()

            # Each zone prediction has equal weight, including in the final batch.
            squared_error += batch_mse * target.numel()
            prediction_count += target.numel()

    if prediction_count == 0:
        raise ValueError("Cannot calculate MSE for an empty loader")
    return squared_error / prediction_count


def save_checkpoint(path, checkpoint):
    # Replace the previous checkpoint only after serialization succeeds.
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def train(
    train_data, validation_data, zone_ids, mean, scale, *, output_dir=Path("outputs"),
    hidden_size=64, dropout=0.1, learning_rate=0.001, batch_size=64,
    max_epochs=50, patience=5, seed=42, resume_from=None, save_epoch=None,
):
    """Fit using train and validation only, and return the path to the best checkpoint."""
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    if len(train_data) == 0 or len(validation_data) == 0:
        raise ValueError("Training and validation both require at least one sample")
    if save_epoch is not None and not 1 <= save_epoch <= max_epochs:
        raise ValueError("save_epoch must be between 1 and max_epochs")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    shuffle_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=shuffle_generator)
    validation_loader = DataLoader(validation_data, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {"hidden_size": hidden_size, "dropout": dropout}
    model = RideDemandLSTM(**model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    output_dir = Path(output_dir)
    checkpoint_path = output_dir / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_kwargs": model_kwargs,
        "seed": seed,
        "training": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
        },
        "split": {
            "history_hours": HISTORY_HOURS,
            "validation_start": str(VALIDATION_START),
            "test_start": str(TEST_START),
            "test_end_exclusive": str(TEST_END),
            "dst_hours": DST_HOURS.astype(str).tolist(),
            "train_samples": len(train_data),
            "validation_samples": len(validation_data),
        },
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "zone_ids": zone_ids.tolist(),
    }

    completed_epoch, best_epoch, stale_epochs = 0, 0, 0
    best_mse, best_state, history = math.inf, None, []
    if resume_from is not None:
        saved = torch.load(resume_from, map_location="cpu", weights_only=True)
        if "optimizer_state_dict" not in saved:
            raise ValueError("Resume requires a training checkpoint such as last.pt or epoch_50.pt")
        for key in ("model_kwargs", "seed", "split", "normalization", "zone_ids"):
            if saved[key] != metadata[key]:
                raise ValueError(f"Resume configuration differs in {key}")
        for key in ("learning_rate", "batch_size", "patience"):
            if saved["training"][key] != metadata["training"][key]:
                raise ValueError(f"Resume configuration differs in {key}")
        if saved["device_type"] != device.type:
            raise ValueError("Resume requires the same device type as the saved run")

        completed_epoch, best_epoch = saved["completed_epoch"], saved["best_epoch"]
        stale_epochs, best_mse = saved["early_stopping_counter"], saved["best_validation_mse"]
        if completed_epoch >= max_epochs or stale_epochs >= patience:
            raise ValueError("No epochs remain under the requested epoch limit and early-stopping rule")
        if save_epoch is not None and save_epoch <= completed_epoch:
            raise ValueError("save_epoch must be after the completed epoch when resuming")
        best_state, history = saved["best_model_state_dict"], saved["history"]
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        # Restore the random streams after model and loader initialization.
        rng = saved["rng"]
        random.setstate(rng["python"])
        algorithm, keys, position, has_gauss, cached_gauss = rng["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
        torch.set_rng_state(rng["torch"])
        shuffle_generator.set_state(rng["shuffle"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)

    # A resumed run copies its history and best model into a fresh directory.
    with (output_dir / "history.csv").open("x", newline="", encoding="utf-8") as history_file:
        writer = csv.writer(history_file)
        writer.writerow(["epoch", "train_mse", "validation_mse"])
        writer.writerows(history)
        history_file.flush()
        if best_state is not None:
            save_checkpoint(checkpoint_path, {**metadata, "model_state_dict": best_state,
                                               "best_epoch": best_epoch, "best_validation_mse": best_mse})
        for epoch in range(completed_epoch + 1, max_epochs + 1):
            train_mse = run_epoch(model, train_loader, device, optimizer)
            optimizer.zero_grad(set_to_none=True)
            validation_mse = run_epoch(model, validation_loader, device)

            if validation_mse < best_mse:
                best_mse, best_epoch = validation_mse, epoch
                # Keep a snapshot because later updates would mutate the live weights.
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
                save_checkpoint(checkpoint_path, {**metadata, "model_state_dict": best_state,
                                                   "best_epoch": best_epoch, "best_validation_mse": best_mse})
            else:
                stale_epochs += 1

            history.append((epoch, train_mse, validation_mse))
            writer.writerow(history[-1])
            history_file.flush()
            algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
            training_state = {
                **metadata, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "completed_epoch": epoch, "best_epoch": best_epoch, "best_validation_mse": best_mse,
                "best_model_state_dict": best_state, "early_stopping_counter": stale_epochs,
                "history": history, "device_type": device.type,
                "rng": {"python": random.getstate(), "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
                        "torch": torch.get_rng_state(), "shuffle": shuffle_generator.get_state(),
                        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
            }
            save_checkpoint(checkpoint_path.with_name("last.pt"), training_state)
            if epoch == save_epoch:
                save_checkpoint(checkpoint_path.with_name(f"epoch_{epoch}.pt"), training_state)
            print(f"Epoch {epoch:02d} | train MSE {train_mse:.4f} | validation MSE {validation_mse:.4f}")
            if stale_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Best epoch {best_epoch} on {device} | validation MSE {best_mse:.4f} | {checkpoint_path}")
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description="Train the NYC ride-demand LSTM",
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-from", type=Path, help="Training checkpoint to continue in a fresh output directory")
    parser.add_argument("--save-epoch", type=int, help="Keep a separate resumable checkpoint at this epoch")
    parser.add_argument("--output-dir", type=Path,
                        help="Start each run in a directory with no existing history.csv")
    args = parser.parse_args()

    datasets, zone_ids, mean, scale = load_datasets()
    train(datasets["train"], datasets["validation"], zone_ids, mean, scale, **vars(args))


if __name__ == "__main__":
    main()
