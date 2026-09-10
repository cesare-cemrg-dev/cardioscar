# tests/unit/test_intensity_range_extraction.py

"""
Tests for persisting the LGE intensity range used to normalize training
targets, so it can later be inverted into the `raw_lge` output field.
"""

import numpy as np
import pytest
import SimpleITK as sitk

from cardioscar.logic.contracts import PreprocessingResult
from cardioscar.logic.orchestrators import save_preprocessing_result
from cardioscar.utilities.io import extract_image_slice_data

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_image_path(tmp_path):
    """
    10x10x10 volume with a unique value per voxel: value = z*100 + y*10 + x.
    Identity spacing/origin/direction, so physical coords == voxel indices.
    """
    array = np.zeros((10, 10, 10), dtype=np.float32)  # (Z, Y, X)
    for z in range(10):
        for y in range(10):
            for x in range(10):
                array[z, y, x] = z * 100 + y * 10 + x

    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image.SetOrigin((0.0, 0.0, 0.0))

    image_path = tmp_path / "synthetic.nii"
    sitk.WriteImage(image, str(image_path))
    return image_path


# ---------------------------------------------------------------------------
# extract_image_slice_data: intensity range
# ---------------------------------------------------------------------------


def test_intensity_range_matches_sampled_subset(synthetic_image_path):
    # Sample only voxels x,y,z in {2, 3} -> known value subset.
    mesh_coords = np.array(
        [[x, y, z] for x in (2, 3) for y in (2, 3) for z in (2, 3)], dtype=np.float64
    )
    expected_values = [z * 100 + y * 10 + x for x, y, z in mesh_coords]

    node_indices, group_ids, intensities, intensity_min, intensity_max = (
        extract_image_slice_data(
            image_path=synthetic_image_path, mesh_coords=mesh_coords
        )
    )

    assert len(node_indices) == len(mesh_coords)
    assert intensity_min == min(expected_values)
    assert intensity_max == max(expected_values)
    # Range is the sampled subset, not the whole volume (0-999).
    assert intensity_max < 999
    assert intensities.min() == pytest.approx(0.0)
    assert intensities.max() == pytest.approx(1.0)


def test_intensity_range_none_when_no_nodes_sampled(synthetic_image_path):
    mesh_coords = np.array([[1000.0, 1000.0, 1000.0]])

    node_indices, group_ids, intensities, intensity_min, intensity_max = (
        extract_image_slice_data(
            image_path=synthetic_image_path, mesh_coords=mesh_coords
        )
    )

    assert len(node_indices) == 0
    assert intensity_min is None
    assert intensity_max is None


# ---------------------------------------------------------------------------
# save_preprocessing_result: conditional .npz keys
# ---------------------------------------------------------------------------


def _make_result(intensity_min, intensity_max) -> PreprocessingResult:
    return PreprocessingResult(
        coordinates=np.random.rand(4, 3).astype(np.float32),
        intensities=np.random.rand(4, 1).astype(np.float32),
        group_ids=np.array([0, 0, 1, 1], dtype=np.int32),
        group_sizes=np.array([2, 2], dtype=np.int32),
        scaler_min=np.zeros(3),
        scaler_max=np.ones(3) * 10,
        n_nodes=4,
        n_groups=2,
        intensity_min=intensity_min,
        intensity_max=intensity_max,
    )


def test_npz_roundtrip_includes_intensity_range_when_present(tmp_path):
    result = _make_result(intensity_min=12.5, intensity_max=845.0)
    output_path = tmp_path / "training.npz"

    save_preprocessing_result(result, output_path)
    data = np.load(output_path)

    assert "intensity_min" in data.files
    assert "intensity_max" in data.files
    assert float(data["intensity_min"]) == 12.5
    assert float(data["intensity_max"]) == 845.0


def test_npz_roundtrip_omits_intensity_range_when_absent(tmp_path):
    result = _make_result(intensity_min=None, intensity_max=None)
    output_path = tmp_path / "training.npz"

    save_preprocessing_result(result, output_path)
    data = np.load(output_path)

    assert "intensity_min" not in data.files
    assert "intensity_max" not in data.files
