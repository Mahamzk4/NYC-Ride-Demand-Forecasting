import torch
from torch import nn


class RideDemandLSTM(nn.Module):
    """Predict next-hour demand for all 263 zones from hourly history and calendar features."""

    def __init__(self, hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=267,
            hidden_size=hidden_size,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size + 4, 263)
        self.softplus = nn.Softplus()

    def forward(self, X: torch.Tensor, calendar_next: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(X)
        # The top layer's final hidden state is the forecast head's history summary.
        features = torch.cat((hidden[-1], calendar_next), dim=1)
        return self.softplus(self.output(features))
