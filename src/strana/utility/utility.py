import numpy as np
import scipy.sparse as spsp
import scipy.spatial.distance as spd

from strana.logging.logger import Logger

logger = Logger("Utility")


def nodeidx_to_dofsidx(nodeidx: np.ndarray) -> np.ndarray:
    """
    Maps node indices to degrees of freedom indices.

    Parameters
    ----------
    nodeidx : (M,) np.ndarray
        Node indices of volumetric mesh with a shape of (M nodes,).

    Returns
    -------
    dofsidx : (3 * M,) np.ndarray
        Degrees of freedom indices with a shape of (3 * M DoFs,).
    """
    dofsidx_idx = np.repeat(nodeidx, 3) * 3
    dofsidx_axis = np.tile(np.array([0, 1, 2]), len(nodeidx))
    return dofsidx_idx + dofsidx_axis


@logger.logprocess("Matrix Slicing")
def sliced_matrix(A: spsp.sparray, i: np.ndarray) -> spsp.sparray:
    if not isinstance(A, spsp.lil_array):
        A = A.tolil()
    return A[i, :][:, i].tocsr()


def sliced_vector(b: np.ndarray, i: np.ndarray) -> np.ndarray:
    if b.ndim == 1:
        return b[i]
    elif b.ndim == 2:
        return b[:, i]
    else:
        raise ValueError("Vector must be 1D or 2D NumPy array.")

def get_voigt_map() -> dict[int, tuple[int, int]]:
    # Order: xx, yy, zz, xy, yz, zx
    return {
        0: (0, 0),  # xx
        1: (1, 1),  # yy
        2: (2, 2),  # zz
        3: (0, 1),  # xy
        4: (1, 2),  # yz
        5: (2, 0),  # zx
    }

def tensor_to_voigt(A: np.ndarray) -> np.ndarray:
    
    # Safety guard: array shape
    if np.shape(A) != (3, 3):
        raise ValueError("Shape of input array must be (3, 3).")

    # Safety guard: array symmetry
    if not np.allclose(A, A.T):
        raise ValueError("Input array is not symmetric.")
    
    # Convert tensor to voigt vector
    b = np.zeros((6,), dtype=np.float64)
    for p, (i, j) in get_voigt_map().items():
        b[p] = A[i, j]

    return b


def voigt_to_tensor(b: np.ndarray) -> np.ndarray:
    
    # Safety guard: array shape
    if np.shape(b) != (6,):
        raise ValueError("Shape of input array must be (6,).")
    
    # Convert voigt vector to tensor
    A = np.zeros((3, 3), dtype=np.float64)
    for p, (i, j) in get_voigt_map().items():
        A[i, j] = A[j, i] = b[p]

    return A

def euclidean_distances(u: np.ndarray) -> np.ndarray:
    """
    Computes the Euclidean distances of a set of points.

    Parameters
    ----------
    u : (M, N) np.ndarray
        Set of points with a shape of (M points, N dimensions).

    Returns
    -------
    ed : (M,) np.ndarray
        Set of Euclidean distances with a shape of (M points,).
    """
    return np.linalg.norm(u, axis=1)


def hausdorff_distance(u: np.ndarray, v: np.ndarray):
    """
    Computes the Hausdorff distance between two sets of points.

    Parameters
    ----------
    u : (M, N) np.ndarray
        Set of points 1 with a shape of (M points, N dimensions).
    v : (M, N) np.ndarray
        Set of points 2 with a shape of (M points, N dimensions).

    Returns
    -------
    hd : float
        Hausdorff distance.

    iu : int
        Index of the point in u that reflect the Hausdorff distance.

    iv : int
        Index of the point in v that reflect the Hausdorff distance.
    """

    hd_drt = spd.directed_hausdorff(u, v)  # directed hausdorff distance
    hd_rvs = spd.directed_hausdorff(v, u)  # reversed hausdorff distance

    # find complete hausdorff distance (find max by index)
    i = np.argmax([hd_drt[0], hd_rvs[0]])
    if i == 0:
        return hd_drt[0], hd_drt[1], hd_drt[2]
    elif i == 1:
        return hd_rvs[0], hd_rvs[2], hd_rvs[1]


def centroid(u: np.ndarray) -> np.ndarray:
    """
    Computes the centroid of a set of points.

    Parameters
    ----------
    u : (M, N) np.ndarray
        Set of points with a shape of (M points, N dimensions).

    Returns
    -------
    c : (N,) np.ndarray
        Centroid of the set of points with a shape of (N dimensions,).
    """
    return np.mean(u, axis=0)


def radii(u: np.ndarray) -> np.ndarray:
    """
    Computes the radius of a set of points.

    Parameters
    ----------
    u : (M, N) np.ndarray
        Set of points with a shape of (M points, N dimensions).

    Returns
    -------
    r : (M,) np.ndarray
        Radiuses of the set of points with a shape of (M points,).
    """
    return euclidean_distances(u - centroid(u))
