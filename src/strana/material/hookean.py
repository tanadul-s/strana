import numpy as np

from strana.material.base import Material


class Hookean(Material):
    def __init__(
        self, youngs_modulus: float, poissons_ratio: float, mass_density: float
    ):

        # Instantiate
        E = self.youngs_modulus = youngs_modulus
        nu = self.poissons_ratio = poissons_ratio
        rho = self.mass_density = mass_density

        # Lamé coefficients
        self._lame1 = (E * nu) / ((1 + nu) * (1 - 2 * nu))  # Bulk Modulus (lambda)
        self._lame2 = E / (2 * (1 + nu))  # Shear Modulus (mu)

    def compute_constitutive_matrix(self) -> np.ndarray:
        """Compute a constitutive matrix `[C]`.

        Returns
        -------
        C : np.ndarray
            Constitutive matrix of shape (6, 6).
        """

        lm = self._lame1
        mu = self._lame2
        C = np.zeros((6, 6), dtype=np.float64)
        C[:3, :3] = lm
        np.fill_diagonal(C[:3, :3], lm + 2 * mu)
        np.fill_diagonal(C[3:, 3:], mu)

        return C

    def compute_infinitesimal_strain_tensor(
        self, B: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        """
        Computes an infinitesimal (or linearized, engineering) strain tensor `{E}`.

        Parameters
        ----------
        B : np.ndarray
            Linear strain-displacement matrix of shape (6, 12).
        u : np.ndarray
            Nodal displacements array of shape (4, 3).

        Returns
        -------
        E : np.ndarray
            Infinitesimal strain tensor of shape (6,).
            
        Notes
        -----
        `{E} = <B> @ {u}`
        """
        E = B @ u.flatten()  # (6,) = (6, 12) @ (12,)
        return E

    def compute_cauchy_stress_tensor(self, E: np.ndarray) -> np.ndarray:
        """
        Computes a Cauchy (or true) stress tensor.

        Parameters
        ----------
        E : np.ndarray
            Infinitesimal strain tensor of shape `(6,)`.

        Returns
        -------
        np.ndarray
            Cauchy stress tensor of shape `(6,)`.
            
        Notes
        -----
        `{S} = [C] @ {E}`
        """
        C = self.compute_constitutive_matrix()  # (6, 6)
        S = C @ E  # (6,) = (6, 6) @ (6,)
        return S
