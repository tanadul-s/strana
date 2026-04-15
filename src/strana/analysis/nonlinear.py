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


class NonlinearAnalysis:

    logger = Logger()

    def __init__(
        self,
        domain: Domain,
        material: Material,
        element: type[Element],
        dt: float | None = None,
        n_steps: int | None = None,
    ):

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
            self._Fint = np.zeros((self._n_dofs,), dtype=np.float64)
            self._U = np.zeros((self._n_dofs,), dtype=np.float64)

        elif self._dt is not None and self._n_steps is not None:  # dynamic
            self._Fext = np.zeros((self._n_steps, self._n_dofs), dtype=np.float64)
            self._Fint = np.zeros((self._n_steps, self._n_dofs), dtype=np.float64)
            self._U = np.zeros((self._n_steps, self._n_dofs), dtype=np.float64)

        # boolean mask for free dofs
        self._dofs_free = np.ones((self._n_dofs,), dtype=bool)

        # constraint
        self._constraints = np.array([], dtype=ConstraintCondition)

        # solver
        self._solver = None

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

    def assemble_mass_matrix(self) -> spsp.sparray:
        nodes = self._domain.initial.vmesh.nodes
        conns = self._domain.initial.vmesh.elems
        elem_volumes = self._domain.initial.vmesh.elem_volumes

        M_sp = spsp.lil_array((self._n_dofs, self._n_dofs))

        # looping over all elements, consider element-by-element
        elems_info = self.logger.progressbar(
            sequence=zip(conns, elem_volumes),
            description="Global Matrices Assembly",
            total=self._domain.initial.vmesh.n_elems,
        )
        for i, (nodeidx, V) in enumerate(elems_info):

            # instantiate
            elem = self._element(self._material)

            # calculate local matrices
            m = elem.compute_mass_matrix(V)

            # assemble local matrices to global matrices
            dofsidx = nodeidx_to_dofsidx(nodeidx)
            dofsidx_map = itertools.product(enumerate(dofsidx), enumerate(dofsidx))
            for (i, I), (j, J) in dofsidx_map:
                M_sp[I, J] += m[i, j]

        # Update the class member only if needed for post-processing/export
        self._M_sp = M_sp.tocsr()
        return self._M_sp

    def assemble_stiffness_matrix(self, U: np.ndarray) -> tuple:
        nodes = self._domain.initial.vmesh.nodes
        conns = self._domain.initial.vmesh.elems
        elem_volumes = self._domain.initial.vmesh.elem_volumes

        Ktan = spsp.lil_array((self._n_dofs, self._n_dofs))
        Fint = np.zeros((self._n_dofs,), dtype=np.float64)

        # looping over all elements, consider element-by-element
        elems_info = self.logger.progressbar(
            sequence=zip(conns, elem_volumes),
            description="Global Matrices Assembly",
            total=self._domain.initial.vmesh.n_elems,
        )
        for nodeidx, V in elems_info:

            # instantiate
            elem = self._element(self._material)
            X = nodes[nodeidx]
            u = U[nodeidx]

            # calculate local matrices
            ktan, fint = elem.compute_nonlinear_stiffness_matrix(X, u, V)

            # assemble local matrices to global matrices
            dofsidx = nodeidx_to_dofsidx(nodeidx)
            dofsidx_map = itertools.product(enumerate(dofsidx), enumerate(dofsidx))
            for (i, I), (j, J) in dofsidx_map:
                Ktan[I, J] += ktan[i, j]
            for i, I in enumerate(dofsidx):
                Fint[I] += fint[i]

        # Update the class member only if needed for post-processing/export
        self._K_sp = Ktan.tocsr()
        self._Fint = Fint

        return self._K_sp, self._Fint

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
    def internal_load_vector(self) -> np.ndarray:
        return self._Fint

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


class NonlinearStructuralStatic(NonlinearAnalysis):

    logger = Logger()

    def __init__(self, domain: Domain, material: Material, element: type[Element]):
        super().__init__(domain, material, element)

        self.logger.loginfo("Linear Structural Static Analysis")
        self.logger.loginfo(
            f"{domain.initial.vmesh.n_nodes} nodes "
            f"({domain.initial.vmesh.n_dofs} DoFs);  "
            f"{domain.initial.vmesh.n_elems} elements"
        )

    def setup_solver(self) -> None:
        pass

    def _newton_raphson_root(
        self,
        Fext_target: np.ndarray,
        U_initial: np.ndarray,
        n_nr: int = 100,
        tol_nr: float = 1.0e-4,
        step_label: str = "",
    ) -> tuple[np.ndarray, bool]:
        """Find the root of nonlinear system of equation by Newton-Raphson method.

        Parameters
        ----------
        Fext_target : np.ndarray
            Global external load vector of shape (n_dofs * 3,).
        U_initial : np.ndarray
            Initial global displacement vector of shape (n_dofs * 3,).
        n_nr : int, optional
            Number of solving iteration, by default 100.
        tol_nr : float, optional
            Tolerance of solution (or convergence criteria), by default 1.0e-4.
        step_label : str, optional
            If load stepping approach is performed, set this argument for logging.

        Returns
        -------
        U_curr : np.ndarray
            Updated global displacement vector of shape (n_dofs * 3,).
        is_converged : bool
            Returns `True` if the iteration finish within defined convergence criteria.

        Notes
        -----
        - `[K]{dU} = {R}`
        - `{U} += {dU}`
        """

        # (1) Instantiate
        i = self._dofs_free
        U_curr = U_initial.copy()

        # (2) Initiate loop
        for i_nr in range(1, n_nr + 1):

            # (3) Assemble [Ktan] and {Fint}
            K_sp, Fint = self.assemble_stiffness_matrix(U_curr.reshape((-1, 3)))

            # (4) Compute imbalance load vector {R}
            R = Fext_target - Fint

            # (5) Slice for free DOFs
            K_free = sliced_matrix(K_sp, i)
            R_free = sliced_vector(R, i)

            # (6) Compute norm of residual vector
            res = np.linalg.norm(R_free)

            # (7) Log
            _step_label = f"{step_label}; " if step_label else ""
            self.logger.loginfo(f"{_step_label}NR: {i_nr}/{n_nr}; Res: {res:.2e}")

            # (8) Check for convergence
            if res < tol_nr:
                self.logger.loginfo(f"NR converge.")
                return U_curr, True

            # (9) Solve for incremental displacement {dU}
            self._solver.set_matrix(K_free)
            dU_free = self._solver.solve(R_free)

            # (10) Increment displacement (update {dU} to {U_curr})
            dU = np.zeros((self._n_dofs,), dtype=np.float64)
            dU[i] = dU_free
            U_curr += dU

        else:
            return U_curr, False

    @logger.logprocess("Solve Single Load Step")
    def solve_single_load_step(self, n_nr: int = 100, tol_nr: float = 1.0e-4) -> np.ndarray:
        """Single step solution.

        Parameters
        ----------
        n_nr : int, optional
            Number of solving iteration, by default 100.
        tol_nr : float, optional
            Tolerance of solution (or convergence criteria), by default 1.0e-4.

        Returns
        -------
        U : np.ndarray
            Updated global displacement vector of shape (n_dofs * 3,).
        """

        # Call the helper with the full external force
        U, converged = self._newton_raphson_root(
            Fext_target=self._Fext,
            U_initial=self._U,
            n_nr=n_nr,
            tol_nr=tol_nr,
        )

        if not converged:
            self.logger.logwarning("NR diverge.")

        self._U = U

        return self._U

    @logger.logprocess("Solve Incremental Load Step")
    def solve_incremental_load_step(
        self, n_load_steps: int = 10, n_nr: int = 100, tol_nr: float = 1.0e-4
    ) -> np.ndarray:
        """Incremental load stepping solution.

        Parameters
        ----------
        n_load_steps : int, optional
            Number of load step, by default 10
        n_nr : int, optional
            Number of solving iteration, by default 100.
        tol_nr : float, optional
            Tolerance of solution (or convergence criteria), by default 1.0e-4.

        Returns
        -------
        U : np.ndarray
            Updated global displacement vector of shape (n_dofs * 3,).
        """

        # (1) Start from current state
        U_curr = self._U

        for step in range(1, n_load_steps + 1):

            # (2) Compute target load for this step
            load_factor = step / n_load_steps
            Fext_step = self._Fext * load_factor

            # (3) Call the helper
            U_curr, converged = self._newton_raphson_root(
                Fext_target=Fext_step,
                U_initial=U_curr,
                n_nr=n_nr,
                tol_nr=tol_nr,
                step_label=f"Load Step: {step}/{n_load_steps}",
            )

            # (4) Stop stepping if we diverge
            if not converged:
                self.logger.logwarning(f"NR diverge at load step {step}.")
                break

            # (5) Update global state after every successful load step
            self._U = U_curr
            self.postprocess(self._U)

        return self._U


class NonlinearStructuralDynamic(NonlinearAnalysis):

    logger = Logger()

    def __init__(
        self,
        domain: Domain,
        material: Material,
        element: Element,
        dt: float,
        n_steps: int,
    ):
        super().__init__(domain, material, element, dt, n_steps)
        self.integrator = None

        self.logger.loginfo(f"Linear Structural Dynamic Analysis")
        self.logger.loginfo(
            f"{domain.initial.vmesh.n_nodes} nodes;  "
            f"{domain.initial.vmesh.n_dofs} DoFs;  "
            f"{domain.initial.vmesh.n_elems} elements"
        )
        self.logger.loginfo(f"{dt} secs time steps;  " f"{n_steps} steps")

    def setup_solver(self):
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
    def solve(self, n: int = None):
        i = self._dofs_free
        if n is None:
            for n in range(self._n_steps - 1):
                self.integrator.predict(n)
            self._U[:, i] = self.integrator.U
        elif isinstance(n, int):
            self.integrator.predict(n)
            self._U[n, i] = self.integrator.U[n]
        return self._U


class NonlinearStructuralDynamic2(NonlinearAnalysis):
    
    logger = Logger()

    def __init__(
        self, 
        domain: Domain, 
        material: Material, 
        element: type[Element],
        dt: float,
        n_steps: int,
        beta: float = 0.25,
        gamma: float = 0.5
    ):
        super().__init__(domain, material, element, dt, n_steps)
        self._dt = dt
        self._n_steps = n_steps
        
        # Newmark-Beta Constants (Average Acceleration Method)
        self.beta = beta
        self.gamma = gamma
        
        # Integration Constants (Pre-calculated for efficiency)
        self.a0 = 1.0 / (self.beta * dt**2)
        self.a1 = self.gamma / (self.beta * dt)
        self.a2 = 1.0 / (self.beta * dt)
        self.a3 = (1.0 / (2.0 * self.beta)) - 1.0
        self.a4 = (self.gamma / self.beta) - 1.0
        self.a5 = (dt / 2.0) * ((self.gamma / self.beta) - 2.0)

        # Initialize State Vectors (Velocity and Acceleration)
        # _U is inherited from NonlinearAnalysis
        self._V = np.zeros_like(self._U)
        self._A = np.zeros_like(self._U)

        self.logger.loginfo("Nonlinear Structural Dynamic Analysis")
        self.logger.loginfo(f"Time Step: {dt}s; Total Steps: {n_steps}")

    def setup_solver(self):
        if self._solver is None:
            raise ValueError("Solver is not set.")
        
        # We pre-slice the Mass Matrix because it is usually constant.
        # We DO NOT slice K here because K changes every iteration.
        i = self._dofs_free
        self._M_free = sliced_matrix(self._M_sp, i)

    def _newton_raphson_dynamic_step(
        self, 
        Fext_next: np.ndarray, 
        U_prev: np.ndarray, 
        V_prev: np.ndarray, 
        A_prev: np.ndarray,
        n_nr: int, 
        tol_nr: float,
        step_label: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """
        Performs the Newton-Raphson loop for a SINGLE time step.
        Solves the dynamic equilibrium: M*a + f_int(u) - f_ext = 0
        """
        i_dofs = self._dofs_free
        
        # 1. Predictor: Start with displacement = previous displacement
        U_curr = U_prev.copy()
        
        # Extract free DOF values for previous step (needed for Newmark update)
        U_prev_free = U_prev[:, i_dofs]
        V_prev_free = V_prev[:, i_dofs]
        A_prev_free = A_prev[:, i_dofs]

        converged = False

        for i_nr in range(1, n_nr + 1):
            
            # --- A. Update Kinematics (Newmark) ---
            # Acceleration depends on the current displacement guess (U_curr)
            # a_t+dt = a0 * (u_t+dt - u_t) - a2 * v_t - a3 * a_t
            
            U_curr_free = U_curr[:, i_dofs]
            
            accel_free = (
                self.a0 * (U_curr_free - U_prev_free) 
                - self.a2 * V_prev_free 
                - self.a3 * A_prev_free
            )

            # --- B. Assemble Static Terms ---
            # Get Tangent Stiffness and Internal Force based on U_curr
            K_sp, Fint = self.assemble_stiffness_matrix(U_curr.reshape((-1, 3)))
            
            K_tan_free = sliced_matrix(K_sp, i_dofs)
            Fint_free = sliced_vector(Fint, i_dofs)
            Fext_free = sliced_vector(Fext_next, i_dofs)
            
            # --- C. Calculate Dynamic Residual ---
            # R = F_ext - F_int - M * a
            Finertia_free = self._M_free @ accel_free
            R_free = Fext_free - Fint_free - Finertia_free
            
            # --- D. Convergence Check ---
            res = np.linalg.norm(R_free)
            self.logger.loginfo(f"{step_label}; NR: {i_nr}/{n_nr}; Res: {res:.2e}")
            
            if res < tol_nr:
                # Calculate final velocity before returning
                # v_t+dt = v_t + a1*(u_t+dt - u_t) - a4*v_t - a5*a_t
                vel_free = (
                    V_prev_free 
                    + self.a1 * (U_curr_free - U_prev_free) 
                    - self.a4 * V_prev_free 
                    - self.a5 * A_prev_free
                )
                
                # Reconstruct full vectors for global storage
                V_curr = np.zeros_like(self._V)
                A_curr = np.zeros_like(self._A)
                V_curr[i_dofs] = vel_free
                A_curr[i_dofs] = accel_free
                
                return U_curr, V_curr, A_curr, True

            # --- E. Form Effective Stiffness ---
            # K_eff = K_tan + a0 * M
            # (The mass term makes the system conditioning better!)
            K_eff = K_tan_free + self.a0 * self._M_free
            
            # --- F. Solve for Increment ---
            self._solver.set_matrix(K_eff)
            dU_free = self._solver.solve(R_free)
            
            # Update Displacement
            dU = np.zeros((self._n_dofs,), dtype=np.float64)
            dU[i_dofs] = dU_free
            U_curr += dU

        # If loop finishes without returning, we diverged
        return U_curr, np.zeros_like(self._V), np.zeros_like(self._A), False

    @logger.logprocess("Solve Dynamic")
    def solve(self, n_nr: int = 20, tol_nr: float = 1.0e-4) -> np.ndarray:
        
        # 0. Initial Conditions
        # Assumes system starts from rest or _U, _V, _A are already set in __init__
        # Ideally, calculate initial acceleration here: a0 = M^-1 * (Fext - Fint)
        
        # Optional: History storage for all steps
        # self.U_history = [self._U.copy()]
        
        for step in range(1, self._n_steps + 1):
            
            # 1. Determine External Force for this time step
            # If Fext is a time-series array (n_steps, n_dofs)
            if self._Fext.ndim == 2 and self._Fext.shape[0] >= self._n_steps:
                 Fext_step = self._Fext[step] 
            else:
                # Fallback: Static Load (Step Load)
                Fext_step = self._Fext 

            # 2. Perform Dynamic Step (The heavy lifting)
            U_new, V_new, A_new, converged = self._newton_raphson_dynamic_step(
                Fext_next=Fext_step,
                U_prev=self._U,
                V_prev=self._V,
                A_prev=self._A,
                n_nr=n_nr,
                tol_nr=tol_nr,
                step_label=f"Time Step: {step}/{self._n_steps}"
            )

            if not converged:
                self.logger.logwarning(f"Solver diverged at time step {step}")
                break
            
            # 3. Update State
            self._U = U_new
            self._V = V_new
            self._A = A_new
            
            # self.U_history.append(self._U.copy())
            
            # 4. Post-process (Write to VTK, etc.)
            self.postprocess(self._U)

        return self._U