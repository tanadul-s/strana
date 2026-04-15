import numpy as np
import scipy.sparse as sp

from strana.damping.base import DampingModeler
from strana.logging.logger import Logger

class RayleighsDamping(DampingModeler):
    
    logger = Logger()
    
    def __init__(self, K: sp.sparray, M: sp.sparray, ratio: float):
        super().__init__()
        self.logger.loginfo(f"Using [bold]Rayleigh's Damping Model[/bold].")
        freqs = self.get_natural_frequencies(K, M)
        self._a, self._b = self.get_coeffs(freq1=freqs[0], freq2=freqs[1], ratio=ratio)
        self.logger.loginfo(f"Rayleigh's Damping Coefficients: a = {self._a:.4f}, b = {self._b:.4f}.")
        
    def get_natural_frequencies(self, K: sp.sparray, M: sp.sparray):
        # Compute eigenvalues (lambda = omega^2)
        n_modes = 2  # number of frequencies you want
        eigenvals, _ = sp.linalg.eigsh(A=K, k=n_modes, M=M, which="LM")  # LM = largest magnitude

        # Convert to natural frequencies (rad/s)
        return np.sqrt(np.abs(eigenvals))
        
    def get_coeffs(self, freq1: float, freq2: float, ratio: float):
        """
        Calculate Rayleigh's damping coefficients.

        Parameters
        ----------
        omega1 : float
            Natural frequency of material for low frequency vibration in rad/s.
        omega2 : float
            Natural frequency of material for high frequency vibration in rad/s.
        xi : float
            Damping ratio (0 to 1).

        Returns
        -------
        alpha : float
            Rayleigh's damping coefficient.
        beta : float
            Rayleigh's damping coefficient.
        """
        w1 = freq1
        w2 = freq2
        x = ratio
        self._a = (2 * w1 * w2 * (x * w2 - x * w1)) / (w2 ** 2 - w1 ** 2)
        self._b = (2 * (x * w2 - x * w1)) / (w2 ** 2 - w1 ** 2)
        return self._a, self._b
    
    @property
    def a(self):
        return self._a
    
    @property
    def b(self):
        return self._b