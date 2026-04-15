import numpy as np
import pyvista as pv

from strana.constraint.base import CollisionDetection
from strana.domain.domain import Domain
from strana.logging.logger import Logger
from strana.utility.utility import euclidean_distances




class RayTracedCollisionDetection(CollisionDetection):
    
    logger = Logger()
    
    @logger.logprocess("Collision Detection")
    def __init__(self, colliding_domain: Domain, collided_domain: Domain, colliding_vnodeidx_fixed: np.ndarray = None):
        
        # prepare the surface meshes for ray tracing (triangulation is required)
        self._colliding_domain = colliding_domain
        self._collided_domain = collided_domain
        obj1 = self._colliding_domain.deformed.smesh.mesh.triangulate()  # deformable body
        obj2 = self._collided_domain.initial.smesh.mesh.triangulate().extract_cells_by_type(pv.CellType.TRIANGLE)  # rigid body
        
        # query the free nodeidx of the colliding domain (to reduce the number of ray traces)
        si1 = self._colliding_domain.deformed.smesh.snodeidx
        if isinstance(colliding_vnodeidx_fixed, np.ndarray): si1_free = np.setdiff1d(si1, colliding_vnodeidx_fixed)
        else: si1_free = si1
        
        # query points and normals
        p1s = obj1.points[si1_free]
        n1s = obj1.point_normals[si1_free]
        n2s = obj2.cell_normals
        
        # step 1: find candidate collision pairs
        p2_cands, p1_cands_idx, c2_cands_idx = obj2.multi_ray_trace(origins=p1s, directions=-n1s, first_point=True)

        # step 2: find the true collision pairs from the candidates
        if np.size(p2_cands) > 0:
            
            # query points and normals, scoped to the candidates
            p2s = p2_cands
            n2s = n2s[c2_cands_idx]
            n1s = n1s[p1_cands_idx]
            
            # filter out the pairs that do not create acute angles (>= 90 degrees; dot product <= 0)
            dot_prods = np.einsum("ij,ij->i", n1s, n2s)  # dot products of n1 and n2 along the rows
            cand_pairs_idx = (dot_prods <= 0)
            
            # query points and normals, scoped to the candidates
            p2s = p2s[cand_pairs_idx]
            p1s = p1s[p1_cands_idx][cand_pairs_idx]
            n1s = n1s[cand_pairs_idx]
            
            # find candidate validating points
            p3s, _, _ = obj2.multi_ray_trace(origins=p2s, directions=n1s, first_point=True)
            
            # filter out false candidate pairs
            d21s = euclidean_distances(p2s - p1s)
            d23s = euclidean_distances(p2s - p3s)
            true_pairs_idx = (d21s <= d23s)
            
            # query true collision pairs
            self._colliding_points = p1s[true_pairs_idx]
            self._collided_points = p2s[true_pairs_idx]
        
        else:
            self._colliding_points = np.empty((0, 3), dtype=float)
            self._collided_points = np.empty((0, 3), dtype=float)
            
    @property
    def colliding_points(self):
        return self._colliding_points
    
    @property
    def collided_points(self):
        return self._collided_points
    
    @property
    def colliding_nodeidx(self):
        tree = self._colliding_domain.deformed.vmesh.tree_nodes
        _, idx = tree.query(self._colliding_points)
        return idx
