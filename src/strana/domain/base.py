from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pyvista as pv
from scipy.spatial.transform import Rotation
from scipy.spatial import KDTree


class MeshBase:
    def __init__(self, mesh: pv.UnstructuredGrid) -> None:
        """
        A constructor of `MeshBase`.

        Parameters
        ----------
        mesh : pv.UnstructuredGrid
            `pyvista` mesh.
        """

        self._mesh: pv.UnstructuredGrid = mesh

    @property
    def nodes(self) -> npt.NDArray:
        """
        An array of nodes coordinates in a mesh.

        Returns
        -------
        npt.NDArray
            A 2D array shape of `(n_nodes, n_dofs_per_nodes)`.
        """
        return np.array(self._mesh.points)

    @nodes.setter
    def nodes(self, array: npt.NDArray) -> None:
        self._mesh.points = array

    @property
    def n_nodes(self) -> int:
        """
        Amount of nodes in a mesh.

        Returns
        -------
        int
            Amount of nodes in a mesh.
        """
        return self._mesh.n_points

    @property
    def n_dofs_per_node(self) -> int:
        """
        A degree of Freedoms (DoFs) of a node.

        Returns
        -------
        int
            A DoFs of a node. Typically, there are 3 DoFs for translation in x, y, and z directions.
        """
        return self.nodes.shape[1]

    @property
    def n_dofs(self) -> int:
        """
        A total Degree of Freedoms (DoFs) of a mesh.

        Returns
        -------
        int
            A DoFs of a mesh.
        """
        return self.n_nodes * self.n_dofs_per_node

    @property
    def tree_nodes(self) -> KDTree:
        """
        A KDTree of nodes coordinate.

        Returns
        -------
        KDTree
            A KDTree of nodes coordinate.
        """
        return KDTree(self.nodes)

    @property
    def elems(self) -> npt.NDArray:
        """
        An array of nodes indices that forming an element (also known as a connection).

        Returns
        -------
        npt.NDArray
            A 2D array shape of `(n_elems, n_nodes_in_elems)`.
        """
        return np.array(self._mesh.cells_dict[self._elem_type])

    @property
    def n_elems(self) -> int:
        """
        Amount of elements in a mesh.

        Returns
        -------
        int
            Amount of elements in a mesh.
        """
        return self.elems.shape[0]

    @property
    def n_nodes_in_elem(self) -> int:
        """
        Amount of nodes that forming an element.

        Returns
        -------
        int
            Amount of nodes that forming an element.
        """
        return self.elems.shape[1]

    @property
    def tree_elems(self) -> KDTree:
        """
        A KDTree of nodes indices that forming an element (or a connection).

        Returns
        -------
        KDTree
            A KDTree of nodes indices that forming an element.
        """
        return KDTree(self.elems)

    @property
    def elemsidx(self) -> npt.NDArray:
        """
        An array of elements indices in a mesh's cell.

        Returns
        -------
        npt.NDArray
            An array with a shape of `(n_elems,)`
        """
        return np.where(self.elems_mask)[0]

    @property
    def elems_mask(self) -> npt.NDArray:
        """
        A boolean mask, which specifies the interested elements in a cell.

        Returns
        -------
        npt.NDArray
            A boolean mask.
        """
        return np.array([])

    @property
    def elems_centroid(self) -> npt.NDArray:
        """
        An array of nodes coordinate, which representing the each element's centroid.

        Returns
        -------
        npt.NDArray
            A 2D array with a shape of `(n_elems, n_dofs_per_node)`.
        """
        return np.array(self._mesh.cell_centers().points[self.elems_mask])

    @property
    def cell_sizes(self) -> pv.DataSet:
        """
        A cell sizes of a mesh.

        Returns
        -------
        pv.DataSet
            A cell sizes of a mesh.
        """
        return self.mesh.compute_cell_sizes()

    @property
    def edge_lengths(self) -> npt.NDArray:
        """
        An array of length of each edge in a mesh.

        Returns
        -------
        npt.NDArray
            An array shape of `(n_edges,)`.
        """
        cell_lengths = self.cell_sizes.cell_data["Length"]
        idx = np.where(cell_lengths != 0.0)[0]
        return cell_lengths[idx]

    @property
    def face_areas(self) -> npt.NDArray:
        """
        An array of area of each face in a mesh.

        Returns
        -------
        npt.NDArray
            An array shape of `(n_faces,)`.
        """
        cell_areas = self.cell_sizes.cell_data["Area"]
        idx = np.where(cell_areas != 0.0)[0]
        return cell_areas[idx]

    @property
    def elem_volumes(self) -> npt.NDArray:
        """
        An array of volume of each element in a mesh.

        Returns
        -------
        npt.NDArray
            An array shape of `(n_elems,)`.
        """
        cell_volumes = self.cell_sizes.cell_data["Volume"]
        idx = np.where(cell_volumes != 0.0)[0]
        return cell_volumes[idx]

    @property
    def volume(self) -> float:
        """
        A total volume of 3D element in a mesh.

        Returns
        -------
        float
            A total volume of 3D element in a mesh.
        """
        return np.sum(self.elem_volumes)

    def transform(
        self,
        goal_position: npt.NDArray = np.array((0, 0, 0)),
        goal_orientation: Rotation = Rotation.from_euler(
            "xyz", (0, 0, 0), degrees=True
        ),
        about_point: npt.NDArray = np.array((0, 0, 0)),
    ) -> None:
        """
        Translates and rotates a mesh. A mesh is updated inplace.
        This method wraps the `pv.DataSetFilters.transform` method by combining the rotation about point feature
        and use the `scipy.Rotation` object as input for the correctness of rotation order.

        Parameters
        ----------
        goal_position : npt.NDArray, optional
            A translation vector with a shape of (3,), by default `np.array([0, 0, 0])`.
        goal_orientation : Rotation, optional
            A `scipy.Rotation` object, by default `Rotation.from_euler("xyz", np.array([0, 0, 0]))`.
        about_point : npt.NDArray, optional
            An array of point coordinate that mesh will be rotated about, by default `np.array([0, 0, 0])`.
        """

        # translate to the desired point
        tf1 = np.eye(4)
        tf1[:3, 3] = about_point

        # transform
        tf2 = np.eye(4, dtype=float)
        tf2[:3, 3] = goal_position
        tf2[:3, :3] = goal_orientation.as_matrix()

        # translate back to the origin
        tf3 = np.eye(4)
        tf3[:3, 3] = -about_point

        # apply transformation
        tf = tf1 @ tf2 @ tf3
        self._mesh.transform(trans=tf, inplace=True)


class VolumetricMesh(MeshBase):
    def __init__(self, mesh: pv.UnstructuredGrid) -> None:
        """
        A constructor of `VolumetricMesh`, which inherits from `MeshBase`.

        Parameters
        ----------
        mesh : pv.UnstructuredGrid
            `pyvista` mesh.
        """
        super().__init__(mesh)
        self._elem_type = pv.CellType.TETRA

    @property
    def mesh(self) -> pv.UnstructuredGrid:
        """
        A volumetric mesh.

        Returns
        -------
        pv.UnstructuredGrid
            A volumetric mesh.
        """
        return self._mesh

    @property
    def elems_mask(self) -> npt.NDArray:
        return np.array(self.elem_volumes != 0.0)


class SurfaceMesh(MeshBase):
    def __init__(self, mesh: pv.UnstructuredGrid) -> None:
        """
        A constructor of `SurfaceMesh`, which inherits from `MeshBase`.

        Parameters
        ----------
        mesh : pv.UnstructuredGrid
            `pyvista` mesh.
        """

        super().__init__(mesh)
        self._elem_type = pv.CellType.TRIANGLE

    @property
    def mesh(self) -> pv.PolyData:
        """
        A surface mesh.

        Returns
        -------
        pv.PolyData
            A surface mesh.
        """
        return self._mesh.extract_surface()

    @property
    def nodes(self) -> npt.NDArray:
        return np.array(self.mesh.points)

    @property
    def snodeidx(self) -> npt.NDArray:
        """
        An array of node indices in a volumetric mesh, which represents a surface mesh.

        Returns
        -------
        npt.NDArray
            An array shape of `(n_elems,)`
        """
        return self._mesh.surface_indices()
