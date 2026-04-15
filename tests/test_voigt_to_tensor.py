import pytest
import numpy as np

from strana.utility.utility import voigt_to_tensor




def test_correct():
    v = np.array([1, 4, 6, 2, 5, 3])
    expected = np.array([[1, 2, 3],
                         [2, 4, 5],
                         [3, 5, 6],])
    result = voigt_to_tensor(v)
    assert np.allclose(result, expected)

def test_wrong_shape():
    v = np.array([1, 4, 6, 2])
    with pytest.raises(ValueError, match="Shape of input array must be"):
        voigt_to_tensor(v)

