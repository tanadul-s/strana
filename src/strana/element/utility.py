import numpy as np




def minor(arr: np.ndarray, i: int, j: int):
    mask = np.ones_like(arr, dtype=bool)
    mask[i, :] = False
    mask[:, j] = False
    minor = arr[mask].reshape(arr.shape[0] - 1, arr.shape[1] - 1)
    return minor

def cofactor(arr: np.ndarray, i: int, j: int):
    return ((-1) ** (i + j)) * minor(arr, i, j)

def tetrahedron_volume(X: np.ndarray):
    x = np.ones((4, 4))
    x[:, 1:] = X
    V = np.abs((np.linalg.det(x)) / 6)
    return V

def amfe_tensor(X, u, material):
    X1, Y1, Z1, X2, Y2, Z2, X3, Y3, Z3, X4, Y4, Z4 = X.flatten()
    u_mat = u.reshape(-1, 3)
    X_mat = X.reshape(-1, 3)

    det = -X1*Y2*Z3 + X1*Y2*Z4 + X1*Y3*Z2 - X1*Y3*Z4 - X1*Y4*Z2 + X1*Y4*Z3 \
            + X2*Y1*Z3 - X2*Y1*Z4 - X2*Y3*Z1 + X2*Y3*Z4 + X2*Y4*Z1 - X2*Y4*Z3 \
            - X3*Y1*Z2 + X3*Y1*Z4 + X3*Y2*Z1 - X3*Y2*Z4 - X3*Y4*Z1 + X3*Y4*Z2 \
            + X4*Y1*Z2 - X4*Y1*Z3 - X4*Y2*Z1 + X4*Y2*Z3 + X4*Y3*Z1 - X4*Y3*Z2
            
    B0_tilde = 1/det*np.array([
        [-Y2*Z3 + Y2*Z4 + Y3*Z2 - Y3*Z4 - Y4*Z2 + Y4*Z3,
            X2*Z3 - X2*Z4 - X3*Z2 + X3*Z4 + X4*Z2 - X4*Z3,
            -X2*Y3 + X2*Y4 + X3*Y2 - X3*Y4 - X4*Y2 + X4*Y3],
        [ Y1*Z3 - Y1*Z4 - Y3*Z1 + Y3*Z4 + Y4*Z1 - Y4*Z3,
            -X1*Z3 + X1*Z4 + X3*Z1 - X3*Z4 - X4*Z1 + X4*Z3,
            X1*Y3 - X1*Y4 - X3*Y1 + X3*Y4 + X4*Y1 - X4*Y3],
        [-Y1*Z2 + Y1*Z4 + Y2*Z1 - Y2*Z4 - Y4*Z1 + Y4*Z2,
            X1*Z2 - X1*Z4 - X2*Z1 + X2*Z4 + X4*Z1 - X4*Z2,
            -X1*Y2 + X1*Y4 + X2*Y1 - X2*Y4 - X4*Y1 + X4*Y2],
        [ Y1*Z2 - Y1*Z3 - Y2*Z1 + Y2*Z3 + Y3*Z1 - Y3*Z2,
            -X1*Z2 + X1*Z3 + X2*Z1 - X2*Z3 - X3*Z1 + X3*Z2,
            X1*Y2 - X1*Y3 - X2*Y1 + X2*Y3 + X3*Y1 - X3*Y2]])

    H = u_mat.T @ B0_tilde
    
    F = H + np.eye(3)
    
    E = 1/2*(H + H.T + H.T @ H)
    S, S_v, C_SE = material.S_Sv_and_C(E)
    B0 = compute_B_matrix(B0_tilde, F)
    K_geo_small = B0_tilde @ S @ B0_tilde.T * det/6
    K_geo = scatter_matrix(K_geo_small, 3)
    K_mat = B0.T @ C_SE @ B0 * det/6
    
    return B0_tilde, F, B0, K_geo_small, K_geo, K_mat, C_SE


def compute_B_matrix(B_tilde, F):
    """
    Compute the B-matrix used in Total Lagrangian Finite Elements.

    Parameters
    ----------
    F : ndarray
        deformation gradient (dx_dX)
    B_tilde : ndarray
        Matrix of the spatial derivative of the shape functions: dN_dX

    Returns
    -------
    B : ndarray
        B matrix such that {delta_E} = B @ {delta_u^e}

    Notes
    -----
    When the Voigt notation is used in this Reference, the variables are
    denoted with curly brackets.
    """

    no_of_nodes = B_tilde.shape[0]
    no_of_dims = B_tilde.shape[1] # spatial dofs per node, i.e. 2 for 2D or 3 for 3D
    b = B_tilde
    B = np.zeros((no_of_dims*(no_of_dims+1)//2, no_of_nodes*no_of_dims))
    F11 = F[0,0]
    F12 = F[0,1]
    F21 = F[1,0]
    F22 = F[1,1]

    if no_of_dims == 3:
        F13 = F[0,2]
        F31 = F[2,0]
        F23 = F[1,2]
        F32 = F[2,1]
        F33 = F[2,2]

    for i in range(no_of_nodes):
        if no_of_dims == 2:
            B[:, i*no_of_dims : (i+1)*no_of_dims] = [
                [F11*b[i,0], F21*b[i,0]],
                [F12*b[i,1], F22*b[i,1]],
                [F11*b[i,1] + F12*b[i,0], F21*b[i,1] + F22*b[i,0]]]
        else:
            B[:, i*no_of_dims : (i+1)*no_of_dims] = [
                [F11*b[i,0], F21*b[i,0], F31*b[i,0]],
                [F12*b[i,1], F22*b[i,1], F32*b[i,1]],
                [F13*b[i,2], F23*b[i,2], F33*b[i,2]],
                [F12*b[i,2] + F13*b[i,1],
                     F22*b[i,2] + F23*b[i,1], F32*b[i,2] + F33*b[i,1]],
                [F13*b[i,0] + F11*b[i,2],
                     F23*b[i,0] + F21*b[i,2], F33*b[i,0] + F31*b[i,2]],
                [F11*b[i,1] + F12*b[i,0],
                     F21*b[i,1] + F22*b[i,0], F31*b[i,1] + F32*b[i,0]]]
    return B

def scatter_matrix(Mat, ndim):
    """
    Scatter the symmetric (geometric stiffness) matrix to all dofs.

    What is basically done is to perform the np.kron(Mat, eye(ndim))

    Parameters
    ----------
    Mat : ndarray
        Matrix that should be scattered
    ndim : int
        number of dimensions of finite element. If it's a 2D element, ndim=2,
        if 3D, ndim=3

    Returns
    -------
    Mat_scattered : ndarray
        scattered matrix

    """
    dof_small_row = Mat.shape[0]
    dof_small_col = Mat.shape[1]
    Mat_scattered = np.zeros((dof_small_row*ndim, dof_small_col*ndim))

    for i in range(dof_small_row):
        for j in range(dof_small_col):
            for k in range(ndim):
                Mat_scattered[ndim*i+k,ndim*j+k] = Mat[i,j]
    return Mat_scattered