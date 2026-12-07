
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


class PerZoneLinearRegression(nn.Module):
    """Fit separate weights for each zone using its demand lags and calendar features."""

    def __init__(self, num_zones: int, history_length: int = 336, calendar_features: int = 4) -> None:
        super().__init__()
        self.history_length = history_length

        # each zone learns its own history and calendar weights
        self.history_weight = nn.Parameter(torch.zeros(num_zones, history_length))
        self.calendar_weight = nn.Parameter(torch.zeros(num_zones, calendar_features))
        self.bias = nn.Parameter(torch.zeros(num_zones))
        self.register_buffer("scale", torch.ones(num_zones))

    def _scaled(self, history: torch.Tensor, target_calendar: torch.Tensor) -> torch.Tensor:
        # predict demand in scaled units
        recent = history[:, -self.history_length :, :] / self.scale

        return (
            (recent * self.history_weight.T).sum(dim=1)
            + target_calendar @ self.calendar_weight.T
            + self.bias
        )

    def forward(self, history: torch.Tensor, target_calendar: torch.Tensor) -> torch.Tensor:
        # convert predictions back to ride counts and remove negative values
        return (self._scaled(history, target_calendar) * self.scale).clamp_min(0)

    def fit(
        self, training, *, epochs=100, batch_size=256, learning_rate=3e-3, validation=None, patience=10,
    ):
        """Fit in scaled units and restore the best validation state when provided."""

        # calculate a training-only scale for each zone
        self.scale = torch.from_numpy(training.targets).mean(dim=0).clamp_min(1)
        train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
        if validation is not None:
            val_loader = DataLoader(validation, batch_size=batch_size)
            val_targets = torch.from_numpy(validation.targets) / self.scale
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        best_loss, best_state, bad_epochs = float("inf"), None, 0

        for _ in range(epochs):
            for history, calendar, targets in train_loader:
                loss = F.mse_loss(self._scaled(history, calendar), targets / self.scale)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if validation is None:
                continue

            # keep the weights with the lowest validation loss
            with torch.no_grad():
                predictions = torch.cat([self._scaled(h, c) for h, c, _ in val_loader])
                val_loss = F.mse_loss(predictions, val_targets).item()

            if val_loss < best_loss:
                best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(self.state_dict()), 0
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                break

        if best_state is not None:
            self.load_state_dict(best_state)

        return self
