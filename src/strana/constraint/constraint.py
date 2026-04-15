import numpy as np

from strana.constraint.base import ContactConstraint
from strana.constraint.collision import RayTracedCollisionDetection
from strana.constraint.contact import PenaltyContact
from strana.domain.domain import Domain
from strana.utility.utility import nodeidx_to_dofsidx



class RayTracedContactConstraint(ContactConstraint):
    def __init__(self):
        pass
        
    def compute(self, colliding_domain: Domain, collided_domain: Domain, k: float = 1.0, vnodeidx_fixed: np.ndarray = None):
        self._collision_detector = RayTracedCollisionDetection(colliding_domain, collided_domain, vnodeidx_fixed)
        n_dofs = colliding_domain.deformed.vmesh.n_dofs
        self._F = np.zeros((n_dofs,), dtype=float)  # global force vector
        
        if self.is_contact:
            self._penalty_contact = PenaltyContact(self.colliding_points, self.collided_points, k)
            colliding_dofsidx = nodeidx_to_dofsidx(self.colliding_nodeidx)
            self._F[colliding_dofsidx] = self._penalty_contact.load_local
        
    @property
    def is_contact(self):
        return True if np.size(self.collided_points) > 0 else False
    
    @property
    def penetrated_distances(self):
        if self.is_contact: 
            return self._penalty_contact.penetrated_distances
        else:
            return np.array([0], dtype=float)  # return array instead of float to enable the max() method
    
    @property
    def colliding_points(self):
        return self._collision_detector.colliding_points
    
    @property
    def collided_points(self):
        return self._collision_detector.collided_points
    
    @property
    def colliding_nodeidx(self):
        return self._collision_detector.colliding_nodeidx
    
    @property
    def load_global(self):
        return self._F
            
