import numpy as np

from strana.material.base import Material
from strana.utility.utility import get_voigt_map


class NeoHookean(Material):

    def __init__(
        self, youngs_modulus: float, poissons_ratio: float, mass_density: float
    ):
        # Instantiate
        E = self.youngs_modulus = youngs_modulus
        nu = self.poissons_ratio = poissons_ratio
        rho = self.mass_density = mass_density

        # Shear Modulus and Bulk Modulus
        self._mu = E / (2 * (1 + nu))  # Shear Modulus (mu)
        self._kp = E / (3 * (1 - 2 * nu))  # Bulk Modulus (kappa)

    def _compute_right_cauchy_deformation_tensor(self, F: np.ndarray) -> np.ndarray:
        I = np.identity(3)
        E = 0.5 * (F.T @ F - I)
        C = (2 * E) + I
        return C

    def _compute_second_piola_kirchhoff_stress_tensor(self, Cinv, J, I1) -> np.ndarray:
        # S = 2 * (dW / dC) = Svol + Siso
        # Svol = K * ln(J) * Cinv
        # Siso = mu * J^(-2/3) * (I - (I1 / 3) * Cinv)

        mu = self._mu
        kp = self._kp
        I = np.identity(3)

        Svol = kp * np.log(J) * Cinv
        Siso = mu * (J ** (-2.0 / 3.0)) * (I - (I1 / 3.0) * Cinv)
        S = Svol + Siso
        return S

    def compute_constitutive_matrix(
        self, F: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes a tangent constitutive matrix `[C]` and 2nd Piola-Kirchhoff stress tensor `[S]`.

        Parameters
        ----------
        F : np.ndarray
            Deformation gradient matrix of shape (3, 3).

        Returns
        -------
        C : np.ndarray
            Tangent constitutive matrix of shape (6, 6).
        S : np.ndarray
            2nd Piola-Kirchhoff stress tensor of shape (3, 3).
        """

        # (1) Instantiate
        mu = self._mu
        kp = self._kp
        I = np.identity(3)

        # (2) Compute right Cauchy deformation tensor `C`
        C = self._compute_right_cauchy_deformation_tensor(F)

        # (3) Compute invariants `I1`, along with `Cinv` and `J`
        Cinv = np.linalg.inv(C)
        J = np.sqrt(np.linalg.det(C))
        I1 = np.trace(C)

        # (4) Compute 2nd Piola-Kirchhoff stress tensor `S`
        S = self._compute_second_piola_kirchhoff_stress_tensor(Cinv, J, I1)

        # (5) Compute tangent constitutive matrix `C`
        # C_ijkl = 4 * d^2 W / dC dC = 2 * dS / dC

        #   (5a) Compute symmetric identity tensor derivative `ICinv` or `-dCinv / dC`
        #       I_Cinv =  0.5 * ((Cinv_ik * Cinv_jl) + (Cinv_il * Cinv_jk)) (used at Cvol and Ciso)
        ICinv = 0.5 * (
            np.einsum("ik,jl->ijkl", Cinv, Cinv) + np.einsum("il,jk->ijkl", Cinv, Cinv)
        )

        #   (5b) Pre-compute tensor products (for efficiency)
        #       (5b1) Cinv_x_Cinv = Cinv_ij * Cinv_kl (used at Cvol and Ciso)
        pCC = np.einsum("ij,kl->ijkl", Cinv, Cinv)
        #       (5b2) I_x_Cinv = I_ij * Cinv_kl (used at Ciso)
        pIC = np.einsum("ij,kl->ijkl", I, Cinv)
        #       (5b3) Cinv_x_I = Cinv_ij * I_kl (used at Ciso)
        pCI = np.einsum("ij,kl->ijkl", Cinv, I)

        #   (5c) Compute volumetric tangent constitutive tensor `Cvol`
        #       Cvol = kappa * ( Cinv_x_Cinv - 2 * ln(J) * ICinv )
        Cvol = kp * (pCC - 2.0 * np.log(J) * ICinv)

        #   (5d) Compute isochoric tangent constitutive tensor `Ciso`
        #       Pbar = I - (1/3) * I1 * Cinv  (Projection-like term)
        #       But explicitly:
        c1 = 2.0 / 3.0 * (I1 * ICinv - pIC - pCI)
        c2 = (2.0 / 9.0) * I1 * pCC
        Ciso = mu * (J ** (-2.0 / 3.0)) * (c1 + c2)

        #   (5e) Compute total tangent constitutive tensor `Ctan`
        Ctan = Cvol + Ciso

        #   (5f) Flatten 4D tensor to 2D matrix
        C = np.zeros((6, 6), dtype=np.float64)
        for p, (i, j) in get_voigt_map().items():
            for q, (k, l) in get_voigt_map().items():
                C[p, q] = Ctan[i, j, k, l]

        return C, S
