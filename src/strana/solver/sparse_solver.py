from typing import Literal

import numpy as np
import scipy.sparse as spsp
import cupy as cp
import cupyx.scipy.sparse as cpsp
import cupyx.scipy.sparse.linalg as cpspla

from strana.logging.logger import Logger


class SparseSolver:
    def __init__(self, device: Literal["cpu", "gpu"] = "cpu") -> None:
        self.MODE_CPU = False
        self.MODE_GPU = False
        if device == "cpu":
            self.MODE_CPU = True
        elif device == "gpu":
            self.MODE_GPU = True
        else:
            self.MODE_CPU = True

    def set_matrix(self) -> None:
        raise NotImplementedError("This method should be overridden by subclasses.")

    def solve(self) -> np.ndarray:
        raise NotImplementedError("This method should be overridden by subclasses.")


class DirectSolver(SparseSolver):

    logger = Logger()

    def __init__(self, device: Literal["cpu", "gpu"] = "cpu") -> None:
        super().__init__(device)
        self.logger.loginfo(f"Solver: [bold]{device.upper()} Direct[/bold] solver.")

    @logger.logprocess("Solver Setup")
    def set_matrix(self, A: spsp.sparray) -> None:

        if not isinstance(A, spsp.csc_array):
            A = spsp.csc_array(A)

        if self.MODE_CPU:
            self._A = A
        elif self.MODE_GPU:
            self._A = cpsp.csc_matrix(A)

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.MODE_CPU:
            x = spsp.linalg.spsolve(self._A, b)
        elif self.MODE_GPU:
            b_gpu = cp.asarray(b)
            x_gpu = cpspla.spsolve(self._A, b_gpu)
            x = x_gpu.get()
        return x


class LUDecompositionSolver(SparseSolver):

    logger = Logger()

    def __init__(self, device: Literal["cpu", "gpu"] = "cpu") -> None:
        super().__init__(device)
        self.logger.loginfo(
            f"Solver: [bold]{device.upper()} LU Decomposition[/bold] solver."
        )

    @logger.logprocess("LU Decomposition")
    def set_matrix(self, A: spsp.sparray) -> None:

        if not isinstance(A, spsp.csc_array):
            A = spsp.csc_array(A)

        if self.MODE_CPU:
            self.LU = spsp.linalg.splu(A)
        elif self.MODE_GPU:
            A_gpu = cpsp.csc_matrix(A)
            self.LU = cpspla.splu(A_gpu)

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.MODE_CPU:
            x = self.LU.solve(b)
        elif self.MODE_GPU:
            b_gpu = cp.asarray(b)
            x_gpu = self.LU.solve(b_gpu)
            x = x_gpu.get()
        return x


class ConjugateGradientSolver(SparseSolver):

    logger = Logger("ConjugateGradientSolver")

    def __init__(
        self,
        preconditioner: Literal["jacobi"] = None,
        device: Literal["cpu", "gpu"] = "cpu",
    ) -> None:
        super().__init__(device)
        self._preconditioner = preconditioner
        self.logger.loginfo(
            f"Using [bold]{device.upper()} Conjugate Gradient[/bold] solver."
        )
        if preconditioner is not None:
            self.logger.loginfo(
                f"Solver: [bold]{preconditioner.capitalize()}[/bold] preconditioner."
            )

    @logger.logprocess("Solver Setup")
    def set_matrix(self, A: spsp.sparray) -> None:
        if not isinstance(A, spsp.csr_array):
            A = spsp.csr_array(A)

        if self.MODE_CPU:
            self.A = A
        elif self.MODE_GPU:
            self.A = cpsp.csr_matrix(A)

        if self._preconditioner == "jacobi":
            diag = self.A.diagonal()
            Minv = 1.0 / diag
            matvec = lambda x: Minv * x
            if self.MODE_CPU:
                self.M = spsp.linalg.LinearOperator(shape=self.A.shape, matvec=matvec)
            elif self.MODE_GPU:
                self.M = cpspla.LinearOperator(shape=self.A.shape, matvec=matvec)
        else:
            self.M = None

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.MODE_CPU:
            x, _ = spsp.linalg.cg(self.A, b, M=self.M)
        elif self.MODE_GPU:
            b_gpu = cp.asarray(b)
            x_gpu, _ = cpspla.cg(self.A, b_gpu, M=self.M)
            x = x_gpu.get()
        return x
