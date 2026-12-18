"""train_model must return the weights of the best epoch, not the last one."""

import numpy as np
import torch

from cardioscar.engines import BayesianNN
from cardioscar.training import trainer
from cardioscar.training.config import TrainingConfig


class _Data:
    def __init__(self, n=8):
        self.coordinates = torch.rand(n, 3)
        self.intensities = torch.rand(n, 1)
        self.group_ids = torch.arange(n)


def test_best_epoch_weights_are_restored(monkeypatch):
    torch.manual_seed(0)
    model = BayesianNN()
    param = next(model.parameters())
    scripted = [0.5, 0.1, 0.9, 0.9, 0.9]  # best epoch = index 1, then divergence
    seen = []

    def fake_loss(predictions, targets, groups, precomputed=None):
        seen.append(param.detach().clone())  # weights before this epoch's step
        value = scripted[len(seen) - 1]
        raw = predictions.mean()
        return raw - raw.detach() + value

    monkeypatch.setattr(trainer, "compute_group_reconstruction_loss", fake_loss)
    config = TrainingConfig(max_epochs=5, early_stopping_patience=3)
    history = trainer.train_model(model, _Data(), [(0, 8)], config, torch.device("cpu"))

    assert history["best_epoch"] == 1
    assert len(history["losses"]) == 5
    # weights after epoch 1 = weights seen at the start of epoch 2
    assert torch.equal(param.detach(), seen[2])
    assert not torch.equal(param.detach(), seen[4])
    assert np.isclose(history["best_loss"], 0.1)
