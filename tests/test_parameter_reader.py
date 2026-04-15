from pathlib import Path

import pytest

from strana.io.parameter_reader import ParameterReader




@pytest.mark.parametrize(
    "path",
    [
        Path("src/strana/parameter/material.yaml"),
        Path("src/strana/parameter/scientific.yaml"),
    ]
)
class TestParameterReader:
    def test_read(self, path):
        ParameterReader(path)
        assert True, f"ParameterReader failed for {path}"
        
    def test_data(self, path):
        reader = ParameterReader(path)
        assert reader.data is not None, f"ParameterReader data is None for {path}"
        assert isinstance(reader.data, dict), f"ParameterReader data is not a dict for {path}"
