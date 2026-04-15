class DampingModeler:
    def __init__(self):
        self._D_global = None
        
    @property
    def damping_matrix(self):
        return self._D_global