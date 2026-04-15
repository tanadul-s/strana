import pytest
import numpy as np
import scipy.sparse as spsp

from strana.solver.sparse_solver import NewtonRaphsonSolver



# def J(x: np.ndarray):
#     x1, x2, x3, x4 = x
#     arr = np.array([[              1,      2,      1,           4],
#                     [2 * x1 + 2 * x2, 2 * x1,      0, 3 * x4 ** 2],
#                     [    3 * x1 ** 2,      0, 2 * x3,           1],
#                     [              0,      3,     x4,          x3],], dtype=float)
#     return spsp.csr_array(arr)

    
# def f(x: np.ndarray):
#     return np.array([-12.700, -11.880, -18.218, -17.100], dtype=float)

def f(x):
    return np.array([
        x[0]**2 + x[1]**2 - 4,
        np.exp(x[0]) + x[1] - 1
    ])

def J(x):
    return spsp.csr_matrix(np.array([
        [2*x[0],        2*x[1]],
        [np.exp(x[0]),      1]
    ]))

# def J(x: np.ndarray):
#     return spsp.csr_array(np.array([[2*x[0], 2*x[1]], [2.0*x[0], -4.0*x[1]]]))


    
# def f(x: np.ndarray):
#     return np.array([np.sum(x**2) - 13.0, x[0]**2 - 2.0*x[1]**2 + 14.0])


def test():
        
    # x0 = np.array([1, 1, 1, 1], dtype=float)
    x0 = np.array([0, 1], dtype=float)
    # x0 = np.array([-20, 20], dtype=float)
    
    solver = NewtonRaphsonSolver("cpu")
    
    
    x, r = solver.solve(J, f, x0, max_iter=10, verbose=True)
    print(f"x = {x}, r = {r:.4f}")
    
    
if __name__ == "__main__":
    test()