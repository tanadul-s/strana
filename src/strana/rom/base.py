from strana.solver.sparse_solver import SparseSolver



class ReducedOrderModel:
    def __init__(self):
        pass
    
    def add_solver(self, solver: SparseSolver):
        self._solver = solver
        self.setup_solver()
        
    def setup_solver(self):
        raise NotImplementedError("The setup_solver method must be implemented in the derived class.")
    
    def solve(self):
        raise NotImplementedError("The solve method must be implemented in the derived class.")
