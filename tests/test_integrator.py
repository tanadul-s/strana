import numpy as np
import scipy.sparse as sp
from strana.solver.integrator import NewmarkBeta
from strana.solver.sparse_solver import LUDecompositionSolver




def test_newmark_beta():
    
    # Reference: Bathe, K.-J. (2014). Finite Element Procedures. Chapter 9.2.3, Example 9.3.
    
    # Integration parameters
    gamma = 0.5
    beta = 0.25
    dt = 0.28
    n_steps = 13
    
    # Matrices
    M = sp.csr_array(np.array([
        [2, 0],
        [0, 1],
    ], dtype=float))
    K = sp.csr_array(np.array([
        [6, -2],
        [-2, 4],
    ], dtype=float))
    C = sp.csr_array(np.array([
        [0, 0],
        [0, 0],
    ], dtype=float))
    
    # Vectors
    F = np.tile(np.array([0, 10], dtype=float), (n_steps, 1))
    U0 = np.array([0, 0,], dtype=float)
    V0 = np.array([0, 0,], dtype=float)
    A0 = np.array([0, 10,], dtype=float)
    Ut_expected = np.array([
        [0., 0.],
        [0.00673, 0.364],
        [0.0505, 1.35],
        [0.189, 2.68],
        [0.485, 4.00],
        [0.961, 4.95],
        [1.58, 5.34],
        [2.23, 5.13],
        [2.76, 4.48],
        [3.00, 3.64],
        [2.85, 2.90],
        [2.28, 2.44],
        [1.40, 2.31],
    ])
    
    # Solver
    solver = LUDecompositionSolver("cpu")
    
    # Newmark-Beta integrator
    integrator = NewmarkBeta(
        gamma=gamma, beta=beta, dt=dt, n_steps=n_steps,
        K=K, C=C, M=M, F=F,
        U0=U0, V0=V0, A0=A0,
        solver=solver
    )
     
    # Predict
    for n in range(n_steps - 1):
        integrator.predict(n)
    
    # Rounding (to match the comparison in textbook)
    Ut_result = np.around(integrator.U, 2)
    Ut_expected = np.around(Ut_expected, 2)
    
    # Assert
    np.testing.assert_allclose(Ut_result, Ut_expected)
    