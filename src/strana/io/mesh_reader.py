from pathlib import Path

import numpy as np
import meshio
import pyvista as pv



class MeshReader:
    def __init__(self) -> None:
        self._mesh = None
    
    def read(self, path: Path) -> pv.UnstructuredGrid | None:
        
        # Read through meshio
        self._mesh = meshio.read(path)
        
        # Gmsh's .msh
        # Remark: PyVista > 0.44.2 are not supported Gmsh
        if path.suffix == ".msh": return self._gmsh_to_ugrid(self._mesh)
        
    def _gmsh_to_ugrid(self, mesh: meshio.Mesh) -> pv.UnstructuredGrid:
        
        # define mapping from string to pv.CellType (int)
        cells_map = {
            "vertex": pv.CellType.VERTEX,
            "line": pv.CellType.LINE,
            "triangle": pv.CellType.TRIANGLE,
            "tetra": pv.CellType.TETRA,
            # TODO: add more type
        }
        
        # apply the mapping to change keys
        mapped_cells_dict = {cells_map[k]: v for k, v in mesh.cells_dict.items()}
        
        # construct pyvista's unstructured grid
        ugrid = pv.UnstructuredGrid(mapped_cells_dict, mesh.points)
        
        # add point_data and cell_data
        for (kp, vp), (kc, vc) in zip(mesh.point_data.items(), mesh.cell_data.items()):
            ugrid.point_data[kp] = np.array(vp)
            ugrid.cell_data[kc] = np.concatenate(vc)

        return ugrid
