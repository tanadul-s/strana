import pytest
import numpy as np

from strana.utility.utility import euclidean_distances




@pytest.mark.parametrize(
    "u, ed_expected",
    [
        (np.array([[0, 0, 0]], dtype=float), np.array([0.0])),
        (np.array([[1, 1, 1]], dtype=float), np.array([np.sqrt(3)])),
        (np.array([[-1, 2, 3]], dtype=float), np.array([np.sqrt(14)])),
        (np.array([[2, -1]], dtype=float), np.array([np.sqrt(5)])),
    ]
)
def test_single_point(u, ed_expected):
    ed_result = euclidean_distances(u)
    np.testing.assert_allclose(ed_result, ed_expected)
    
    
@pytest.mark.parametrize(
    "u, ed_expected",
    [
        (
            np.array([[-1, 2, 3],
                      [0.25, -0.33, 1.66],], dtype=float),
            np.array([np.sqrt(14),
                      np.sqrt((0.25 ** 2) + ((-0.33) ** 2) + (1.66 ** 2))], dtype=float)
        ),
        (
            np.array([[2, -1],
                      [1.1, -3.4],], dtype=float),
            np.array([np.sqrt(5),
                      np.sqrt((1.1 ** 2) + ((-3.4) ** 2))], dtype=float)
        ),
    ]
)
def test_multiple_points(u, ed_expected):
    ed_result = euclidean_distances(u)
    np.testing.assert_allclose(ed_result, ed_expected)
    

@pytest.mark.parametrize(
    "u, ed_expected",
    [
        (np.array([[]], dtype=float).reshape((0, 3)), np.array([], dtype=float)),
        (np.array([[]], dtype=float).reshape((0, 2)), np.array([], dtype=float)),
    ]
)
def test_empty_point(u, ed_expected):
    u = np.array([[]], dtype=float).reshape((0, 3))
    ed_result = euclidean_distances(u)
    ed_expected = np.array([], dtype=float)
    np.testing.assert_allclose(ed_result, ed_expected)


@pytest.mark.parametrize(
    "u",
    [
        np.array([1, 2, 3], dtype=float),
        np.array([1, 2], dtype=float)
    ]
)
def test_1d(u):
    with pytest.raises(ValueError):
        euclidean_distances(u)