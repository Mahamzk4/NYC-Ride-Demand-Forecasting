import pytest


torch = pytest.importorskip("torch")
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.lstm import RideDemandLSTM
from preprocessing.create_sequences import DATA_DIR, load_datasets


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("training", [True, False])
def test_output_shape_and_range(batch_size, training):
    model = RideDemandLSTM().train(training)
    X = torch.randn(batch_size, 168, 267)
    calendar_next = torch.zeros(batch_size, 4)

    with torch.no_grad():
        predictions = model(X, calendar_next)
        if not training:
            torch.testing.assert_close(predictions, model(X, calendar_next))

    assert predictions.shape == (batch_size, 263)
    assert predictions.dtype == torch.float32
    assert torch.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_default_architecture_and_parameter_count():
    model = RideDemandLSTM()
    assert model.lstm.input_size == 267
    assert model.lstm.hidden_size == 64
    assert model.lstm.num_layers == 2
    assert model.lstm.dropout == 0.1
    assert model.lstm.batch_first
    assert (model.output.in_features, model.output.out_features) == (68, 263)
    assert sum(param.numel() for param in model.parameters() if param.requires_grad) == 136_675


def test_projection_uses_top_hidden_state_and_all_calendar_features():
    model = RideDemandLSTM(hidden_size=8, dropout=0.2).eval()
    X = torch.ones(2, 168, 267)
    calendar_next = torch.tensor([[0., 1., 0., 1.], [1., 0., -0.5, -0.5]])

    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.weight[:12] = torch.eye(12)
        _, (hidden, _) = model.lstm(X)
        predictions = model(X, calendar_next)

    torch.testing.assert_close(predictions[:, :8], F.softplus(hidden[1]))
    torch.testing.assert_close(predictions[:, 8:12], F.softplus(calendar_next))
    assert model.lstm.dropout == 0.2


def test_real_batch_forward_backward():
    if not all((DATA_DIR / name).is_file() for name in ("hourly_zone_matrix_clean.csv", "zone_ids.csv")):
        pytest.skip("Local cleaned CSVs are needed for the real-batch test")

    datasets, zone_ids, _, _ = load_datasets()
    X, calendar_next, target = next(iter(DataLoader(datasets["train"], batch_size=4)))
    model = RideDemandLSTM().train()
    predictions = model(X, calendar_next)
    assert predictions.shape == target.shape == (4, len(zone_ids))
    assert torch.isfinite(predictions).all() and (predictions >= 0).all()

    loss = F.mse_loss(predictions, target)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert torch.count_nonzero(model.output.weight.grad[:, -4:]) > 0

    model.eval()
    with torch.inference_mode():
        predictions = model(X, calendar_next)
    assert predictions.shape == target.shape
    assert torch.isfinite(predictions).all() and (predictions >= 0).all()
