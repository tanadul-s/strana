import numpy as np

from strana.element.tet4 import Tet4
from strana.material.base import Material



def test_F():
    material = Material()
    element = Tet4(material)
    
    # This is exactly a (4, 3) array
    X = np.array([
        [0.0, 0.0, 0.0],  # Global node 0
        [0.8, 0.0, 0.0],  # Global node 1
        [0.0, 1.1, 0.0],  # Global node 2
        [0.0, 0.0, 0.7],  # Global node 3
    ])

    # Assume some arbitrary displacement for these nodes
    u = np.array([
        [0.0, 0.0, 0.0],  # Node 0: fixed
        [0.1, 0.05, 0.0], # Node 1: small stretch and shear
        [0.05, 0.1, 0.0], # Node 2: small shear and stretch
        [0.0, 0.0, 0.08], # Node 3: stretch in z
    ])
    
    element.initial_coordinates = X
    element.coordinates_displacement = u
    element.deformation_gradient_tensor

if __name__ == "__main__":

    test_F()