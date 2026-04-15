from strana.domain.domain import Domain
from strana.multibody.base import MultibodySimulation




class MultibodyContactSimulation(MultibodySimulation):
    def __init__(self, colliding_domain: Domain, collided_domain: Domain):
        super().__init__()
        
        self._colliding_domain = colliding_domain
        self._collided_domain = collided_domain
        
    @property
    def colliding_domain(self):
        return self._colliding_domain
    
    @property
    def collided_domain(self):
        return self._collided_domain