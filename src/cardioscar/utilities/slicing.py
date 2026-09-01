# src/cardioscar/utilities/slicing.py

"""
Slice Plane Utilities

Converts 2D slices of a medical image into VTK surfaces positioned in
physical space. Used to overlay image data on a mesh in ParaView.

Following pycemrg principles:
- Stateless: image in, grid out
- No file I/O (the caller reads and writes)
"""

import logging
import numpy as np
import SimpleITK as sitk
import pyvista as pv

logger = logging.getLogger(__name__)

AXIS_MAP = {'x': 0, 'y': 1, 'z': 2}


def count_slices(image: sitk.Image, slice_axis: str = 'z') -> int:
    """
    Count the slices available along an axis.

    Args:
        image: SimpleITK image.
        slice_axis: Axis to slice along ('x', 'y' or 'z').

    Returns:
        Number of slices along that axis.
    """
    return image.GetSize()[AXIS_MAP[slice_axis]]


def extract_slice_as_structured_grid(
    image: sitk.Image,
    slice_idx: int,
    slice_axis: str = 'z'
) -> pv.StructuredGrid:
    """
    Extract a 2D slice and create a StructuredGrid positioned in physical space.

    Uses StructuredGrid (not ImageData) because we need to apply the full
    affine transform (origin + direction matrix) to position the oblique slice.

    Args:
        image: SimpleITK image.
        slice_idx: Index of the slice along slice_axis.
        slice_axis: Axis to slice along ('x', 'y' or 'z').

    Returns:
        StructuredGrid with the slice intensities in point_data['intensity'].
    """
    # Get metadata
    size = image.GetSize()  # (X, Y, Z)

    # Extract 2D array
    img_array = sitk.GetArrayFromImage(image)  # (Z, Y, X)

    if slice_axis == 'z':
        slice_2d = img_array[slice_idx, :, :]  # (Y, X)
        grid_shape = (size[0], size[1])  # (nx, ny) for meshgrid
        # Create index arrays for this slice
        x_indices = np.arange(size[0])
        y_indices = np.arange(size[1])
        xx, yy = np.meshgrid(x_indices, y_indices, indexing='xy')
        zz = np.full_like(xx, slice_idx)

        # Stack as (n_points, 3) in (X, Y, Z) order
        voxel_indices = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    elif slice_axis == 'y':
        slice_2d = img_array[:, slice_idx, :]  # (Z, X)
        grid_shape = (size[0], size[2])
        x_indices = np.arange(size[0])
        z_indices = np.arange(size[2])
        xx, zz = np.meshgrid(x_indices, z_indices, indexing='xy')
        yy = np.full_like(xx, slice_idx)
        voxel_indices = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    else:  # x
        slice_2d = img_array[:, :, slice_idx]  # (Z, Y)
        grid_shape = (size[1], size[2])
        y_indices = np.arange(size[1])
        z_indices = np.arange(size[2])
        yy, zz = np.meshgrid(y_indices, z_indices, indexing='xy')
        xx = np.full_like(yy, slice_idx)
        voxel_indices = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    # Transform voxel indices to physical coordinates
    # For each voxel index (x, y, z), compute:
    #   physical = origin + direction @ (index * spacing)
    physical_coords = np.array([
        image.TransformIndexToPhysicalPoint(tuple(int(i) for i in idx))
        for idx in voxel_indices
    ])

    # Create StructuredGrid
    # Reshape coords to grid shape
    nx, ny = grid_shape
    x = physical_coords[:, 0].reshape((ny, nx))
    y = physical_coords[:, 1].reshape((ny, nx))
    z = physical_coords[:, 2].reshape((ny, nx))

    grid = pv.StructuredGrid(x, y, z)

    # Add intensity as point data
    # Transpose slice_2d to match (ny, nx) -> (nx, ny) then flatten
    grid.point_data['intensity'] = slice_2d.T.ravel()

    return grid
