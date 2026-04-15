import pytest
import numpy as np

from strana.utility.utility import nodeidx_to_dofsidx




@pytest.mark.parametrize(
    "nodeidx, dofsidx_expected",
    [
        (np.array([5], dtype=int), np.array([15, 16, 17], dtype=int)),
        (np.array([4, 6, 8], dtype=int), np.array([12, 13, 14, 18, 19, 20, 24, 25, 26], dtype=int)),
        (np.array([], dtype=int), np.array([], dtype=int)),
    ]
)
def test_1d(nodeidx, dofsidx_expected):
    dofsidx_result = nodeidx_to_dofsidx(nodeidx)
    np.testing.assert_array_equal(dofsidx_result, dofsidx_expected)
    
    
@pytest.mark.parametrize(
    "nodeidx, dofsidx_expected",
    [
        (
            np.array([[4,  6,  8],
                      [4, 10, 11],
                      [4,  1,  2],], dtype=int),
            np.array([12, 13, 14, 18, 19, 20, 24, 25, 26,
                      12, 13, 14, 30, 31, 32, 33, 34, 35,
                      12, 13, 14,  3,  4,  5,  6,  7,  8,], dtype=int)
        ),
        (
            np.array([[]], dtype=int),
            np.array([], dtype=int)
        ),
    ]
)
def test_2d(nodeidx, dofsidx_expected):
    dofsidx_result = nodeidx_to_dofsidx(nodeidx.flatten())
    np.testing.assert_array_equal(dofsidx_result, dofsidx_expected)
    