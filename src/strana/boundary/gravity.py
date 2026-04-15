import numpy as np
import scipy.sparse as spsp

from strana.boundary.base import NeumannBoundaryCondition
from strana.logging.logger import Logger


class GravityLoad(NeumannBoundaryCondition):
    
    logger = Logger()
    
    def __init__(self, M: spsp.sparray, g: float = 9.81e+3, g_dofidx: int = 2):
        super().__init__()
        self._M = M
        n_nodes = int(self._M.shape[0] / 3)
        g_nodal = np.array([0., 0., 0.])
        g_nodal[g_dofidx] = -abs(g)
        self._g_global = np.tile(g_nodal, n_nodes)
       
    @property
    @logger.logprocess("Gravity Load Modeling")
    def load_global(self):
        return self._M @ self._g_global