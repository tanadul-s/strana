import numpy as np

from strana.constraint.base import ContactLoadModeler
from strana.logging.logger import Logger
from strana.utility.utility import euclidean_distances


class PenaltyContact(ContactLoadModeler):
    
    logger = Logger()
    
    def __init__(self, colliding_points: np.ndarray, collided_points: np.ndarray, k: float = 1.0):
        super().__init__()
        self._colliding_points = colliding_points
        self._collided_points = collided_points
        self._n_points = len(colliding_points)  # number of collision pairs
        self._n_dofs = self._n_points * 3  # number of degrees of freedom
        self._d = collided_points - colliding_points  # penetration vectors
        self._k = k
        
    @property
    def contact_stiffness(self):
        return self._k
    
    @property
    def penetration_vectors(self):
        return self._d
    
    @property
    def penetrated_distances(self):
        return euclidean_distances(self._d)
    
    @property
    @logger.logprocess("Contact Load Modeling")
    def load_local(self):
        return self._k * self._d.flatten()  # contact forces vector