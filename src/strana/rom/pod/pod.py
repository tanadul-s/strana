import numpy as np
import scipy.sparse as sp

from strana.analysis.linear import LinearAnalysis
from strana.logging.logger import Logger
from strana.rom.base import ReducedOrderModel
from strana.utility.utility import sliced_matrix, sliced_vector


class ProperOrthogonalDecomposition(ReducedOrderModel):

    logger = Logger()

    def __init__(self, full_analysis: LinearAnalysis):
        self.logger.loginfo(
            "Model Order Reduction: [bold]Proper Orthogonal Decomposition[/bold]."
        )
        self._fom = full_analysis
        self._dofs_free_full = self._fom.dofs_free
        self._K_full = self._fom.stiffness_matrix
        self._Fext_full = self._fom.external_load_vector
        self._U_full = self._fom.displacement_vector

    @logger.logprocess("Singular Value Decomposition")
    def add_snapshot_displacements(self, M: np.ndarray, n: int):
        self.logger.loginfo(
            f"{M.shape[0]} DoFs;  " f"{M.shape[1]} snapshots;  " f"{n} modes used."
        )
        self.n = n
        self._B, self._S, self._VT = np.linalg.svd(M)

    def setup_solver(self):
        if self._solver is None:
            raise ValueError(
                "Solver is not set. Please set a solver before calling setup_solver."
            )

        i = self._dofs_free_full
        K = sliced_matrix(self._K_full, i)
        Fext = sliced_vector(self._Fext_full, i)
        self._Vred = self.reduced_basis[i]

        A = sp.csr_array(self._Vred.T @ K @ self._Vred)  # (n_modes, n_modes)
        self._b = self._Vred.T @ Fext  # (n_modes,)

        self._solver.set_matrix(A)

    @logger.logprocess("Solve")
    def solve(self):
        i = self._dofs_free_full
        q = self._solver.solve(self._b)
        self._U_full[i] = self._Vred @ q
        return self._U_full

    @property
    def full_basis(self):
        return self._B

    @property
    def reduced_basis(self):
        return self._B[:, : self.n]
