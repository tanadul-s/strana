from typing import Literal

import numpy as np
import pyvista as pv

from strana.boundary.base import NeumannBoundaryCondition
from strana.domain.domain import Domain
from strana.logging.logger import Logger
from strana.utility.utility import nodeidx_to_dofsidx



class BuoyancyLoad(NeumannBoundaryCondition):
    
    logger = Logger()
    
    def __init__(self, domain: Domain, state: Literal["initial", "deformed"] = "deformed", h_fluid: float = 0.0, rho_fluid: float = 997.0e-6, g: float = 9.81e+3):
        super().__init__()
        self._domain = domain
        if state == "initial": self._mesh = self._domain.initial
        elif state == "deformed": self._mesh = self._domain.deformed
        self._rho_fluid = rho_fluid
        self._g = g

        # find elemidx of surface cells from area
        A_global = self._mesh.vmesh.cell_sizes.cell_data["Area"]  # face areas: (n_cells,)
        ei_surf = np.where(A_global != 0.0)[0]  # elemidx: (n_surf_cells,)
        
        # find the components of surface cells
        A_surf = A_global[ei_surf]  # face areas: (n_surf_cells,)
        n_surf = self._mesh.smesh.mesh.triangulate().extract_cells_by_type(pv.CellType.TRIANGLE).cell_normals  # normals: (n_surf_cells * 2, 3)
        c_surf = self._mesh.smesh.mesh.extract_cells(ei_surf).cell_centers()  # face centroids: (n_surf_cells, 3)
        
        # find elemidx of submerged cells (submerged cells are the subset of surface cells)
        self.ei_sbmrg = np.where(c_surf.points[:, 2] <= h_fluid)[0]  # elemidx: (n_sbmrg_cells, 3)
        
        # find the components of submerged cells
        self.A_sbmrg = A_surf[self.ei_sbmrg]  # face areas: (n_sbmrg_cells,)
        self.n_sbmrg = n_surf[self.ei_sbmrg]  # normals: (n_sbmrg_cells, 3)
        self.ni_sbmrg = self._mesh.smesh.elems[self.ei_sbmrg]  # nodeidx: (n_sbmrg_cells, 3)
        c_sbmrg = c_surf.points[self.ei_sbmrg]  # face centroids: (n_sbmrg_cells, 3)
        self.dh_sbmrg = np.abs(h_fluid - c_sbmrg[:, 2])  # submerged depths: (n_sbmrg_cells,)
    
    @property
    @logger.logprocess("Buoyancy Load Modeling")
    def load_global(self):
        
        # reinstantiate variables
        rho = self._rho_fluid
        g = abs(self._g)
        dh = self.dh_sbmrg
        A = self.A_sbmrg
        n = self.n_sbmrg
        ni = self.ni_sbmrg
        
        # calculate local force vector acting on each face
        f = (rho * g * dh * A) / 3  # magnitude of force vector: (n_sbmrg_cells,)
        F_local = np.einsum("i,ij->ij", f, -n)  # force vector: (n_sbmrg_cells, 3)

        # find dofsidx to calculate global force vector
        F_local = np.repeat(F_local, 3, axis=0)
        dofsidx = nodeidx_to_dofsidx(ni.flatten())
        F_global = np.zeros((self._mesh.vmesh.n_dofs,), dtype=float)

        # assemble global force vector
        np.add.at(F_global, dofsidx, F_local.flatten())
        
        return F_global
    