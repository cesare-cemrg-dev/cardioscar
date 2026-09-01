# src/cardioscar/utils_cli.py

"""
CardioScar Utilities CLI

Command-line interface for the support tools around the scar
reconstruction workflow. Uses Click for argument parsing and delegates
all work to the orchestrators.

Installed as the `cardioscar-utils` command.
"""

import logging
from pathlib import Path

import click

# Setup logging
from pycemrg.core.logs import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version="0.2.0")
def utils():
    """
    CardioScar utilities: support tools for scar reconstruction workflows.

    Authors: Ahmet Sen, Martin J. Bishop, Jose Alonso Solis-Lemus
    """
    pass


@utils.command(name='image-to-slices')
@click.option('--image', type=click.Path(exists=True, path_type=Path), required=True,
              help='Path to medical image (NIfTI, NRRD)')
@click.option('--output-dir', type=click.Path(path_type=Path), required=True,
              help='Directory to write the .vtk slice planes into')
@click.option('--slice-axis', type=click.Choice(['x', 'y', 'z']), default='z',
              help='Axis to slice along (default: z)')
@click.option('--slice-indices', type=str,
              help='Comma-separated slice indices (e.g., "0,3,6,9"). If not provided, uses ALL slices.')
@click.option('--slice-name-prefix', type=str, default='slice',
              help="Prefix for output slice files (default: 'slice')")
def image_to_slices(image, output_dir, slice_axis, slice_indices, slice_name_prefix):
    """
    Write VTK slice planes from a medical image, for ParaView overlay.

    Each plane sits in physical space, so oblique images stay aligned
    with the mesh.
    """
    from cardioscar.logic.orchestrators import generate_slice_planes
    from cardioscar.logic.contracts import SlicePlanesRequest

    parsed_indices = None
    if slice_indices:
        parsed_indices = [int(i.strip()) for i in slice_indices.split(',')]

    request = SlicePlanesRequest(
        image_path=image,
        output_dir=output_dir,
        slice_axis=slice_axis,
        slice_indices=parsed_indices,
        slice_name_prefix=slice_name_prefix,
    )

    generate_slice_planes(request)

    logger.info("ParaView workflow:")
    logger.info("  1. Load all slice_*.vtk + input_model.vtk")
    logger.info("  2. Color slices by 'intensity'")
    logger.info("  3. Adjust slice opacity to see mesh through them")
    logger.info("  4. Verify: Does bright ring in LGE align with LV cavity?")
    logger.info("  5. Verify: Does scar (bright in LGE) appear in LV or RV wall?")


if __name__ == '__main__':
    utils()
