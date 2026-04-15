from pathlib import Path
import itertools
import copy

import numpy as np
import scipy.sparse as spsp

from strana.constraint.base import ConstraintCondition
from strana.domain.domain import Domain
from strana.damping.base import DampingModeler
from strana.damping.rayleigh import RayleighsDamping
from strana.element.base import Element
from strana.material.base import Material
from strana.logging.logger import Logger
from strana.solver.integrator import NewmarkBeta
from strana.solver.sparse_solver import SparseSolver
from strana.utility.utility import nodeidx_to_dofsidx, sliced_matrix, sliced_vector


class LinearAnalysis:

    logger = Logger()

    def __init__(
        self,
        domain: Domain,
        material: Material,
        element: type[Element],
        dt: float | None = None,
        n_steps: int | None = None,
    ) -> None:

        # inputs
        self._domain = domain
        self._material = material
        self._element = element
        self._n_dofs = self._domain.initial.vmesh.n_dofs

        # simulation time constants for dynamic simulation
        self._dt = dt
        self._n_steps = n_steps

        # global matrices
        self._K_sp = spsp.lil_array((self._n_dofs, self._n_dofs))
        self._C_sp: spsp.sparray | None = None
        self._M_sp = spsp.lil_array((self._n_dofs, self._n_dofs))

        # global vectors
        if self._dt is None and self._n_steps is None:  # static
            self._Fext = np.zeros((self._n_dofs,), dtype=np.float64)
            self._U = np.zeros((self._n_dofs,), dtype=np.float64)

        elif self._dt is not None and self._n_steps is not None:  # dynamic
            self._Fext = np.zeros((self._n_steps, self._n_dofs), dtype=np.float64)
            self._U = np.zeros((self._n_steps, self._n_dofs), dtype=np.float64)

        # boolean mask for free dofs
        self._dofs_free = np.ones((self._n_dofs,), dtype=bool)

        # constraint
        self._constraints = np.array([], dtype=ConstraintCondition)

        # solver
        self._solver: SparseSolver | None = None

    def add_external_load(self, F: np.ndarray) -> None:
        self._Fext += F

    def add_displacement(self, dofsidx: np.ndarray, U: float | np.ndarray) -> None:
        if isinstance(U, float):
            if U == 0.0:
                self._dofs_free[dofsidx] = False  # fixed displacements
            else:
                self._U[dofsidx] = U  # prescribed constant displacements
        elif isinstance(U, np.ndarray) and (dofsidx.shape == U.shape):
            self._U[dofsidx] = U  # prescribed displacements

    def add_damping(self, damping: DampingModeler) -> None:
        if isinstance(damping, RayleighsDamping):
            self._C_sp = (damping.a * self._M_sp) + (
                damping.b * self._K_sp
            )  # csr_array

    def add_constraint(self, constraint: ConstraintCondition) -> None:
        self._constraints = np.append(self._constraints, constraint)

    def assemble(self) -> None:
        nodes = self._domain.initial.vmesh.nodes
        conns = self._domain.initial.vmesh.elems
        elem_volumes = self._domain.initial.vmesh.elem_volumes

        # looping over all elements, consider element-by-element
        elems_info = self.logger.progressbar(
            sequence=zip(conns, elem_volumes),
            description="Global Matrices Assembly",
            total=self._domain.initial.vmesh.n_elems,
        )
        for nodeidx, V in elems_info:

            # instantiate
            X = nodes[nodeidx]
            elem = self._element(self._material)

            # calculate local matrices
            m = elem.compute_mass_matrix(V)
            k = elem.compute_linear_stiffness_matrix(X, V)

            # assemble local matrices to global matrices
            dofsidx = nodeidx_to_dofsidx(nodeidx)
            dofsidx_map = itertools.product(enumerate(dofsidx), enumerate(dofsidx))
            for (i, I), (j, J) in dofsidx_map:
                self._M_sp[I, J] += m[i, j]
                self._K_sp[I, J] += k[i, j]

        self._M_sp = self._M_sp.tocsr()
        self._K_sp = self._K_sp.tocsr()

    def add_solver(self, solver: SparseSolver) -> None:
        self._solver = solver
        self.setup_solver()

    def setup_solver(self) -> None:
        raise NotImplementedError(
            "The setup_solver method must be implemented in the derived class."
        )

    def solve(self) -> None:
        raise NotImplementedError(
            "The solve method must be implemented in the derived class."
        )

    def postprocess(self, U: np.ndarray | None = None) -> None:
        if U is None:
            U = self._U
        disp_coord = U.reshape((-1, 3))
        disp_mag = np.linalg.norm(disp_coord, axis=1)

        self._domain.deformed = copy.deepcopy(self._domain.initial)
        self._domain.deformed.vmesh.nodes += disp_coord
        self._domain.deformed.vmesh.mesh["Displacement"] = disp_mag

    def export_results(self, results_name: str) -> None:

        # directory
        dir = Path("results") / results_name

        # create output directory if it does not exist
        dir.mkdir(parents=True, exist_ok=True)

        # save components
        spsp.save_npz(dir / "M.npz", self._M_sp)
        if self._C_sp is not None:
            spsp.save_npz(dir / "C.npz", self._C_sp)
        spsp.save_npz(dir / "K.npz", self._K_sp)
        np.savez_compressed(dir / "U.npz", self._U)
        np.savez_compressed(dir / "Fext.npz", self._Fext)
        np.savez_compressed(dir / "dofs_free.npz", self._dofs_free)

        # log
        self.logger.loginfo(f"Result is saved at {dir}.")

    def export_snapshot(self, results_name: str) -> None:

        # directory
        dir = Path("results") / results_name

        # create output directory if it does not exist
        dir.mkdir(parents=True, exist_ok=True)

        # save components
        snapshot_path = dir / "Usnap.npz"
        if snapshot_path.exists():
            with np.load(snapshot_path) as existing:
                combined = np.vstack([existing["U"], self._U])  # add new row
            np.savez_compressed(snapshot_path, U=combined)
        else:
            np.savez_compressed(snapshot_path, U=self._U)
            np.savez_compressed(dir / "dofs_free.npz", self._dofs_free)

        # log
        self.logger.loginfo(f"Snapshot is saved at {dir}.")

    @property
    def stiffness_matrix(self) -> spsp.sparray:
        return self._K_sp.tocsr()

    @property
    def damping_matrix(self) -> spsp.sparray:
        if self._C_sp is not None:
            return self._C_sp.tocsr()
        else:
            raise ValueError(
                "Damping matrix is not defined. Please add a damping model."
            )

    @property
    def mass_matrix(self) -> spsp.sparray:
        return self._M_sp.tocsr()

    @property
    def external_load_vector(self) -> np.ndarray:
        return self._Fext

    @property
    def displacement_vector(self) -> np.ndarray:
        return self._U

    @property
    def dofs_free(self) -> np.ndarray:
        return self._dofs_free

    @property
    def constraints(self) -> np.ndarray:
        return self._constraints

    @property
    def is_constraint_set(self) -> bool:
        return True if np.size(self._constraints) else False


class LinearStructuralStatic(LinearAnalysis):

    logger = Logger()

    def __init__(self, domain: Domain, material: Material, element: Element) -> None:
        super().__init__(domain, material, element)

        self.logger.loginfo("Linear Structural Static Analysis")
        self.logger.loginfo(
            f"{domain.initial.vmesh.n_nodes} nodes "
            f"({domain.initial.vmesh.n_dofs} DoFs);  "
            f"{domain.initial.vmesh.n_elems} elements"
        )

    def setup_solver(self) -> None:
        if self._solver is None:
            raise ValueError(
                "Solver is not set. Please set a solver before calling setup_solver."
            )

        i = self._dofs_free
        K = sliced_matrix(self._K_sp, i)
        self._solver.set_matrix(K)

    @logger.logprocess("Solve")
    def solve(self) -> np.ndarray:
        i = self._dofs_free
        Fext_free = sliced_vector(self._Fext, i)
        self._U[i] = self._solver.solve(Fext_free)
        return self._U


class LinearStructuralDynamic(LinearAnalysis):

    logger = Logger()

    def __init__(
        self,
        domain: Domain,
        material: Material,
        element: Element,
        dt: float,
        n_steps: int,
    ) -> None:
        super().__init__(domain, material, element, dt, n_steps)
        self.integrator = None

        self.logger.loginfo(f"Linear Structural Dynamic Analysis")
        self.logger.loginfo(
            f"{domain.initial.vmesh.n_nodes} nodes;  "
            f"{domain.initial.vmesh.n_dofs} DoFs;  "
            f"{domain.initial.vmesh.n_elems} elements"
        )
        self.logger.loginfo(f"{dt} secs time steps;  " f"{n_steps} steps")

    def setup_solver(self) -> None:
        if self._solver is None:
            raise ValueError(
                "Solver is not set. Please set a solver before calling setup_solver."
            )

        i = self._dofs_free
        K = sliced_matrix(self._K_sp, i)
        M = sliced_matrix(self._M_sp, i)
        C = sliced_matrix(self._C_sp, i) if self._C_sp is not None else None
        Fext = sliced_vector(self._Fext, i)

        # Newmark-Beta integrator
        self.integrator = NewmarkBeta(
            gamma=0.5,
            beta=0.25,
            dt=self._dt,
            n_steps=self._n_steps,
            K=K,
            C=C,
            M=M,
            F=Fext,
            solver=self._solver,
        )

    @logger.logprocess("Solve")
    def solve(self, n: int | None = None) -> np.ndarray:
        i = self._dofs_free
        if n is None:
            for n in range(self._n_steps - 1):
                self.integrator.predict(n)
            self._U[:, i] = self.integrator.U
        elif isinstance(n, int):
            self.integrator.predict(n)
            self._U[n, i] = self.integrator.U[n]
        return self._U
