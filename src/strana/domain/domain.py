from pathlib import Path
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.domain.base import SurfaceMesh, VolumetricMesh
from strana.io.mesh_reader import MeshReader


class Mesh:
    def __init__(self, mesh: Path | pv.UnstructuredGrid) -> None:
        if isinstance(mesh, Path):
            try:
                _vmesh = pv.read(mesh)
            except:
                _mr = MeshReader()
                _vmesh = _mr.read(mesh)
        elif isinstance(mesh, pv.UnstructuredGrid):
            _vmesh = mesh

        self.vmesh = VolumetricMesh(_vmesh)
        self.smesh = SurfaceMesh(_vmesh)

    def transform(
        self,
        goal_position: npt.NDArray = np.array((0, 0, 0)),
        goal_orientation: Rotation = Rotation.from_euler(
            "xyz", (0, 0, 0), degrees=True
        ),
        about_point: npt.NDArray = np.array((0, 0, 0)),
    ) -> None:
        """
        Translates and rotates a mesh. A mesh is updated inplace. This method wraps `MeshBase.transform`.
        For lower level, this method wraps the `pv.DataSetFilters.transform` method by combining the rotation about point feature
        and use the `scipy.Rotation` object as input for the correctness of rotation order.


        Parameters
        ----------
        goal_position : np.ndarray, optional
            A translation vector with a shape of (3,), by default `np.array([0, 0, 0])`.
        goal_orientation : Rotation, optional
            A `scipy.Rotation` object, by default `Rotation.from_euler("xyz", np.array([0, 0, 0]))`.
        about_point : np.ndarray, optional
            An array of point coordinate that mesh will be rotated about, by default `np.array([0, 0, 0])`.
        """

        self.vmesh.transform(goal_position, goal_orientation, about_point)
        # transform only volumetric mesh is enough,
        # because the surface mesh is derived from the same address


class Domain:
    def __init__(self, mesh: Path | pv.UnstructuredGrid) -> None:
        self.initial = Mesh(mesh)
        self.deformed = None
