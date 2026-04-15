import numpy as np
import scipy.sparse as spsp

from strana.solver.sparse_solver import SparseSolver
from strana.logging.logger import Logger


class SingleStepIntegrator:
    def __init__(self):
        pass


class NewmarkBeta(SingleStepIntegrator):

    logger = Logger()

    def __init__(
        self,
        gamma: float,
        beta: float,
        dt: float,
        n_steps: int,
        K: spsp.sparray,
        M: spsp.sparray,
        F: np.ndarray,
        solver: SparseSolver,
        C: spsp.sparray | None = None,
        U0: np.ndarray | None = None,
        V0: np.ndarray | None = None,
        A0: np.ndarray | None = None,
    ):
        super().__init__()

        self.logger.loginfo("Using [bold]Newmark Beta[/bold] integrator.")

        # Reference: Bathe, K.-J. (2014). Finite Element Procedures. Chapter 9.2.3.

        # A. Initialize parameters

        #   1. Form matrices
        n_dofs = K.shape[0]
        self.K = K
        self.C = (
            C
            if C is not None
            else spsp.csr_array(np.zeros((n_dofs, n_dofs), dtype=np.float64))
        )
        self.M = M
        self.F = F
        self.U = np.zeros((n_steps, n_dofs), dtype=np.float64)
        self.V = np.zeros((n_steps, n_dofs), dtype=np.float64)
        self.A = np.zeros((n_steps, n_dofs), dtype=np.float64)
        self.Feff = np.zeros((n_steps, n_dofs), dtype=np.float64)
        self.solver = solver

        #   2. Initialize U, V, A at t=0
        self.U[0] = 0 if U0 is None else U0
        self.V[0] = 0 if V0 is None else V0
        self.A[0] = 0 if A0 is None else A0

        #   3. Initialize time step and integration parameters
        gamma_criteria = 0.5
        if gamma < 0.5:
            raise ValueError(
                f"Gamma must be greater than or equal to {gamma_criteria:.2f}"
            )

        beta_criteria = 0.25 * ((0.5 + gamma) ** 2)
        if beta < beta_criteria:
            raise ValueError(
                f"Beta must be greater than or equal to {beta_criteria:.2f}"
            )

        #   4. Calculate integration constants
        self.a = np.zeros((8,), dtype=float)
        self.a[0] = 1 / (beta * (dt**2))
        self.a[1] = gamma / (beta * dt)
        self.a[2] = 1 / (beta * dt)
        self.a[3] = (1 / (2 * beta)) - 1
        self.a[4] = (gamma / beta) - 1
        self.a[5] = (dt / 2) * ((gamma / beta) - 2)
        self.a[6] = dt * (1 - gamma)
        self.a[7] = gamma * dt

        #   5. Form effective stiffness matrix
        Keff = (self.K) + (self.a[0] * self.M) + (self.a[1] * self.C)
        self.solver.set_matrix(Keff)

    def predict(self, i: int):

        # B. For each time step, calculate the following:

        #   0. Instantiate
        M = self.M
        C = self.C
        U = self.U
        V = self.V
        A = self.A
        F = self.F
        Feff = self.Feff
        a = self.a

        #   1. Calculate effective force vector of the next time step
        Feff[i + 1] = (
            (F[i + 1])
            + (M @ ((a[0] * U[i]) + (a[2] * V[i]) + (a[3] * A[i])))
            + (C @ ((a[1] * U[i]) + (a[4] * V[i]) + (a[5] * A[i])))
        )

        #   2. Solve for displacement vector of the next time step
        U[i + 1] = self.solver.solve(Feff[i + 1])

        #   3. Calculate acceleration vector of the next time step
        A[i + 1] = (a[0] * (U[i + 1] - U[i])) - (a[2] * V[i]) - (a[3] * A[i])

        #   4. Calculate velocity vector of tbe next time step
        V[i + 1] = (V[i]) + (a[6] * A[i]) + (a[7] * A[i + 1])

        return U[i + 1], V[i + 1], A[i + 1], Feff[i + 1]
