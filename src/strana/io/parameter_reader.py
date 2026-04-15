from pathlib import Path

import yaml




class ParameterReader:
    def __init__(self, path: Path):
        with open(path, 'r') as f:
            self.__data = yaml.load(f, yaml.Loader)
        
    def get_value(self, key: str = None, value: str = None):
        if key is not None and value is not None:
            return self.__data[key][value]
        elif key is not None and value is None:
            return self.__data[key]
        elif key is None and value is None:
            return self.__data
        
    @property
    def data(self) -> dict:
        return self.__data
