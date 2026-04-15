import pytest
import numpy as np

from strana.utility.utility import tensor_to_voigt




def test_correct():
    A = np.array([
        [1, 2, 3],
        [2, 4, 5],
        [3, 5, 6]
    ])
    expected = np.array([1, 4, 6, 2, 5, 3])
    result = tensor_to_voigt(A)
    assert np.allclose(result, expected)

def test_wrong_shape():
    A = np.array([[1, 2], [2, 3]])
    with pytest.raises(ValueError, match="Shape of input array must be"):
        tensor_to_voigt(A)

def test_not_symmetric():
    A = np.array([
        [1, 2, 3],
        [0, 4, 5],
        [3, 0, 6]
    ])
    with pytest.raises(ValueError, match="Input array is not symmetric"):
        tensor_to_voigt(A)
