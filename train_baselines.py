
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import evaluate
from models.baseline.historical_avg import HistoricalAverageBaseline
from models.baseline.linear_regression import PerZoneLinearRegression
from models.baseline.seasonal_naive import SeasonalNaiveBaseline
from preprocessing.create_sequences import load_datasets


RESULTS_DIR = Path("results/baselines")


@torch.no_grad()
def predict(model: torch.nn.Module, dataset) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=256)
    if isinstance(model, PerZoneLinearRegression):
        return torch.cat([model(history, calendar) for history, calendar, _ in loader])
    return torch.cat([model(history) for history, _, _ in loader])


def main() -> None:
    torch.manual_seed(0)
    datasets, zone_ids, _, _ = load_datasets()
    seasonal = SeasonalNaiveBaseline()

    # select the best historical averaging window using validation MAE
    weeks_mae = {}
    for weeks in range(1, 5):
        candidate = HistoricalAverageBaseline(weeks=weeks)
        data = datasets["validation"].with_raw_history(candidate.period * weeks)
        weeks_mae[weeks] = evaluate(predict(candidate, data), torch.from_numpy(data.targets))["mae"]
    historical = HistoricalAverageBaseline(weeks=min(weeks_mae, key=weeks_mae.get))

    # train regression using the previous 336 hours for each zone
    regression = PerZoneLinearRegression(len(zone_ids))
    regression.fit(
        datasets["train"].with_raw_history(regression.history_length),
        validation=datasets["validation"].with_raw_history(regression.history_length),
    )

    models = {
        "seasonal_naive": (seasonal, seasonal.period),
        "historical_average": (historical, historical.period * historical.weeks),
        "linear_regression": (regression, regression.history_length),
    }

    # this runner fits models; evaluate.py loads the saved report checkpoints
    split_names = [("train", "train"), ("val", "validation")]
    if "--test" in sys.argv:
        split_names.append(("test", "test"))

    rows = []
    for name, (model, lookback) in models.items():
        for label, split in split_names:
            data = datasets[split].with_raw_history(lookback)
            rows.append({"model": name, "split": label,
                         **evaluate(predict(model, data), torch.from_numpy(data.targets))})

    # save the evaluation metrics for each model and dataset split
    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
