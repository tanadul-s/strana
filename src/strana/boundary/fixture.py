from typing import Literal

import numpy as np
from scipy.sparse import lil_array

from strana.boundary.base import DirichletBoundaryCondition
from strana.domain.domain import Domain
from strana.logging.logger import Logger
from strana.utility.utility import nodeidx_to_dofsidx



class Fixture(DirichletBoundaryCondition):
    
    logger = Logger()
    
    def __init__(self, domain: Domain):
        super().__init__()
        self._domain = domain
    
    @logger.logprocess("Fixture Constraint")
    def set_by_threshold(self, plane: Literal["xy", "xz", "yz"], direction: Literal["-", "+"], value: float):

        # instantiate
        smesh = self._domain.initial.smesh
        snodes = smesh.nodes
        snodeidx = smesh.snodeidx
        n_dofs = self._domain.initial.vmesh.n_dofs
        
        # find surface nodes indices that within the criteria
        if plane == "yz": _axis = 0
        elif plane == "xz": _axis = 1
        elif plane == "xy": _axis = 2
        if direction == "-": snodeidx_fixed = np.where(snodes[:, _axis] <= value)[0]
        elif direction == "+": snodeidx_fixed = np.where(snodes[:, _axis] >= value)[0]
        
        # maps surface nodes indices to volumetric nodes indices
        vnodeidx_fixed = snodeidx[snodeidx_fixed]
        
        # maps volumetric nodes indices to dof
        dofsidx_fixed = nodeidx_to_dofsidx(vnodeidx_fixed)
        
        return dofsidx_fixed, vnodeidx_fixed
        
        