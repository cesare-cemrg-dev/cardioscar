# tests/unit/test_raw_lge_inference.py

"""
Tests for the `raw_lge` output field: persisting the intensity range through
checkpoint dataset_info, denormalizing at inference, and conditional writing
onto the output mesh.
"""

import numpy as np
import pytest
import pyvista as pv
import torch

from cardioscar.engines import BayesianNN
from cardioscar.logic.contracts import InferenceRequest, InferenceResult
from cardioscar.logic.orchestrators import (
    fine_tune_scar_model,
    save_inference_result,
    train_scar_model,
)
from cardioscar.logic.reconstruction import ReconstructionLogic
from cardioscar.training.config import FineTuneConfig, TrainingConfig

# ---------------------------------------------------------------------------
# Shared synthetic data
# ---------------------------------------------------------------------------


def _make_training_npz(path, with_intensity_range: bool):
    n_nodes = 10
    kwargs = dict(
        coordinates=np.random.rand(n_nodes, 3).astype(np.float32),
        intensities=np.random.rand(n_nodes, 1).astype(np.float32),
        group_ids=np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32),
        group_sizes=np.array([5, 5], dtype=np.int32),
        scaler_min=np.zeros(3),
        scaler_max=np.ones(3) * 10,
    )
    if with_intensity_range:
        kwargs["intensity_min"] = 100.0
        kwargs["intensity_max"] = 500.0
    np.savez(path, **kwargs)


_TINY_CONFIG = dict(
    max_epochs=2,
    early_stopping_patience=2,
    batch_size=10,
    mc_samples=1,
    hidden_size=8,
    n_hidden_layers=1,
)


# ---------------------------------------------------------------------------
# train_scar_model / fine_tune_scar_model: dataset_info propagation
# ---------------------------------------------------------------------------


def test_train_scar_model_propagates_intensity_range(tmp_path):
    npz_path = tmp_path / "training.npz"
    _make_training_npz(npz_path, with_intensity_range=True)

    checkpoint = train_scar_model(
        npz_path, TrainingConfig(**_TINY_CONFIG), device=torch.device("cpu")
    )

    assert checkpoint["dataset_info"]["intensity_min"] == 100.0
    assert checkpoint["dataset_info"]["intensity_max"] == 500.0


def test_train_scar_model_intensity_range_none_when_absent(tmp_path):
    npz_path = tmp_path / "training.npz"
    _make_training_npz(npz_path, with_intensity_range=False)

    checkpoint = train_scar_model(
        npz_path, TrainingConfig(**_TINY_CONFIG), device=torch.device("cpu")
    )

    assert checkpoint["dataset_info"]["intensity_min"] is None
    assert checkpoint["dataset_info"]["intensity_max"] is None


def test_fine_tune_scar_model_propagates_intensity_range(tmp_path):
    pretrain_npz = tmp_path / "pretrain.npz"
    _make_training_npz(pretrain_npz, with_intensity_range=False)
    pretrained_checkpoint = train_scar_model(
        pretrain_npz, TrainingConfig(**_TINY_CONFIG), device=torch.device("cpu")
    )
    checkpoint_path = tmp_path / "pretrained.pth"
    torch.save(pretrained_checkpoint, checkpoint_path)

    finetune_npz = tmp_path / "finetune.npz"
    _make_training_npz(finetune_npz, with_intensity_range=True)

    finetuned = fine_tune_scar_model(
        training_data_path=finetune_npz,
        checkpoint_path=checkpoint_path,
        config=FineTuneConfig(training=TrainingConfig(**_TINY_CONFIG)),
        device=torch.device("cpu"),
    )

    assert finetuned["dataset_info"]["intensity_min"] == 100.0
    assert finetuned["dataset_info"]["intensity_max"] == 500.0


# ---------------------------------------------------------------------------
# ReconstructionLogic.run_inference: denormalization
# ---------------------------------------------------------------------------


def _make_checkpoint(tmp_path, intensity_min, intensity_max):
    model = BayesianNN(dropout_rate=0.1, hidden_size=8, n_hidden_layers=1)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "hyperparameters": {
            "dropout_rate": 0.1,
            "hidden_size": 8,
            "n_hidden_layers": 1,
        },
        "dataset_info": {
            "n_nodes": 10,
            "n_groups": 2,
            "scaler_min": np.zeros(3),
            "scaler_max": np.ones(3) * 10,
        },
    }
    if intensity_min is not None:
        checkpoint["dataset_info"]["intensity_min"] = intensity_min
        checkpoint["dataset_info"]["intensity_max"] = intensity_max

    checkpoint_path = tmp_path / "model.pth"
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def test_run_inference_denormalizes_to_raw_lge(tmp_path):
    checkpoint_path = _make_checkpoint(
        tmp_path, intensity_min=100.0, intensity_max=500.0
    )
    mesh_coords = np.random.rand(6, 3) * 10

    request = InferenceRequest(
        model_checkpoint_path=checkpoint_path,
        mesh_path=tmp_path / "unused.vtk",
        mc_samples=2,
    )
    result = ReconstructionLogic().run_inference(
        request, mesh_coords, torch.device("cpu")
    )

    assert result.raw_lge_predictions is not None
    expected = result.mean_predictions * (500.0 - 100.0) + 100.0
    assert result.raw_lge_predictions == pytest.approx(expected)


def test_run_inference_raw_lge_none_when_checkpoint_lacks_range(tmp_path):
    checkpoint_path = _make_checkpoint(tmp_path, intensity_min=None, intensity_max=None)
    mesh_coords = np.random.rand(6, 3) * 10

    request = InferenceRequest(
        model_checkpoint_path=checkpoint_path,
        mesh_path=tmp_path / "unused.vtk",
        mc_samples=2,
    )
    result = ReconstructionLogic().run_inference(
        request, mesh_coords, torch.device("cpu")
    )

    assert result.raw_lge_predictions is None


# ---------------------------------------------------------------------------
# save_inference_result: conditional raw_lge scalar field
# ---------------------------------------------------------------------------


def _make_inference_result(n_points, raw_lge):
    return InferenceResult(
        mean_predictions=np.random.rand(n_points),
        std_predictions=np.random.rand(n_points) * 0.1,
        binary_predictions=None,
        n_nodes=n_points,
        mean_scar_probability=0.5,
        mean_uncertainty=0.05,
        raw_lge_predictions=raw_lge,
    )


def test_save_inference_result_writes_raw_lge_when_present(tmp_path):
    n_points = 5
    mesh_path = tmp_path / "mesh.vtk"
    pv.PolyData(np.random.rand(n_points, 3)).save(mesh_path)

    result = _make_inference_result(
        n_points, raw_lge=np.random.rand(n_points) * 400 + 100
    )
    output_path = tmp_path / "output.vtk"

    save_inference_result(result, mesh_path, output_path)
    saved_mesh = pv.read(output_path)

    assert "raw_lge" in saved_mesh.array_names


def test_save_inference_result_omits_raw_lge_when_absent(tmp_path):
    n_points = 5
    mesh_path = tmp_path / "mesh.vtk"
    pv.PolyData(np.random.rand(n_points, 3)).save(mesh_path)

    result = _make_inference_result(n_points, raw_lge=None)
    output_path = tmp_path / "output.vtk"

    save_inference_result(result, mesh_path, output_path)
    saved_mesh = pv.read(output_path)

    assert "raw_lge" not in saved_mesh.array_names
