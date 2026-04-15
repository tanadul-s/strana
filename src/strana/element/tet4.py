import numpy as np

from strana.element.base import Element
from strana.material.base import Material
from strana.utility.utility import tensor_to_voigt


class Tet4(Element):
    def __init__(self, material: Material) -> None:

        # Constants
        self._name = "Tet4"
        self._n_dofs_per_node = 3
        self._n_nodes_per_elem = 4
        self._n_dofs_per_elem = self._n_dofs_per_node * self._n_nodes_per_elem
        self._coordinate_shape = (self._n_nodes_per_elem, self._n_dofs_per_node)

        # Instances
        self._material = material

    @property
    def name(self) -> str:
        return self._name

    def _compute_shape_function_gradient_matrix(self, X: np.ndarray) -> np.ndarray:
        """Computes a shape function gradient matrix `[H]` for a `Tet4` element.

        This function calculates the gradients of shape functions in global
        coordinates (X, Y, Z) using the inverse of the element coordinate matrix.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array of shape (4, 3).

        Returns
        -------
        H : np.ndarray
            Shape function gradient matrix of shape (4, 3).
            `[[dN1/dX, dN1/dY, dN1/dZ],
              [dN2/dX, dN2/dY, dN2/dZ],
              [dN3/dX, dN3/dY, dN3/dZ],
              [dN4/dX, dN4/dY, dN4/dZ]]`.

        Notes
        -----
        `[H] = [inv([A]).T]`
        """

        # shape function:
        #   N[i](x, y, z) = a[i] + b[i]*x + c[i]*y + d[i]*z
        #   where N[i] = 1 at node i and 0 at other nodes

        # gradient of shape function:
        #   grad(N[i]) = {0, dN[i]/dx, dN[i]/dy, dN[i]/dz}
        #              = {0,     b[i],     c[i],     d[i]}
        #   therefore, it require only b[i], c[i], d[i] to compute the gradients.

        # shape function can be represented in matrix form involving the Kronecker delta function and matrix A:
        #   [A] @ {a[i], b[i], c[i], d[i]} = {D[1, i], D[2, i], D[3, i], D[4, i]}
        #         {a[i], b[i], c[i], d[i]} = inv([A]) @ {D[1, i], D[2, i], D[3, i], D[4, i]}
        #   where D[j, i] is the Kronecker delta function, i.e., 1 at node i == j, 0 otherwise,
        #         i is the local node index,
        #         and j is the global node index obtained from X.
        #   for example, in case i == 1,
        #         {a[i], b[i], c[i], d[i]} = inv([A]) @ {1, 0, 0, 0}
        #         {a[i], b[i], c[i], d[i]} = {inv([A])[0, 0], inv([A])[1, 0], inv([A])[2, 0], inv([A])[3, 0]}
        #         a[i] = inv([A])[0, 0]
        #         b[i] = inv([A])[1, 0] = dN[i]/dx
        #         c[i] = inv([A])[2, 0] = dN[i]/dy
        #         d[i] = inv([A])[3, 0] = dN[i]/dz

        A = np.ones((4, 4), dtype=np.float64)
        A[:, 1:] = X
        Ainv = np.linalg.inv(A)
        H = Ainv[1:].T  # (3, 4).T -> (4, 3)
        return H

    def _compute_displacement_gradient_matrix(
        self, u: np.ndarray, H: np.ndarray
    ) -> np.ndarray:
        """
        Parameters
        ----------
        u : np.ndarray
            Nodal displacements array of shape (4, 3).
        H : np.ndarray
            Shape function gradient matrix of shape (4, 3).

        Returns
        -------
        l : np.ndarray
            Displacement gradient matrix of shape (3, 3).
            `[[du/dX, du/dY, du/dZ],
              [dv/dX, dv/dY, dv/dZ],
              [dw/dX, dw/dY, dw/dZ]]`.

        Notes
        -----
        `[l] = <{u}.T> @ {H}`
        """

        l = u.T @ H  # (3, 3) = (3, 4) @ (4, 3)
        return l

    def _compute_deformation_gradient_matrix(
        self, X: np.ndarray, u: np.ndarray, H: np.ndarray
    ) -> np.ndarray:
        """Computes a deformation gradient matrix `[F]` for a `Tet4` element.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array of shape (4, 3).
        u : np.ndarray
            Nodal displacements array of shape (4, 3).
        H : np.ndarray
            Shape function gradient matrix of shape (4, 3).

        Returns
        -------
        F : np.ndarray
            Deformation gradient matrix of shape (3, 3).

        Raises
        ------
        ValueError
            Negative `det(F)` or `J` matrix.

        Notes
        -----
        `[F] = <{x}.T> @ {H}`
        """

        x = X + u  # (4, 3)
        F = x.T @ H  # (3, 3) = (3, 4) @ (4, 3)

        J = np.linalg.det(F)
        if J < 0:
            raise ValueError("J is negative")
        else:
            return F

    def _compute_material_strain_displacement_matrix(
        self, H: np.ndarray, u: np.ndarray = np.zeros((4, 3), dtype=np.float64)
    ) -> np.ndarray:
        """Computes a material strain-displacement matrix `<B>` for a `Tet4` element.

        Parameters
        ----------
        H : np.ndarray
            Shape function gradient matrix of shape (4, 3).
        u : np.ndarray
            Nodal displacements array of shape (4, 3).

        Returns
        -------
        B : np.ndarray
            Material strain-displacement matrix of shape (6, 12).

        Notes
        -----
        `<B> = <BL> + <BNL>`
        """

        # Instantiate
        BL = np.zeros((6, 12), dtype=np.float64)
        BNL = np.zeros((6, 12), dtype=np.float64)

        l = self._compute_displacement_gradient_matrix(u, H)

        # Unpack displacement gradients for readability
        # l11 = du/dX, l12 = du/dY, etc.
        # Bathe notation uses l11 for row 1 col 1
        # l11, l12, l13 = l[0]  # u derivatives
        # l21, l22, l23 = l[1]  # v derivatives
        # l31, l32, l33 = l[2]  # w derivatives
        du, dv, dw = l.T  # Unpack (3, 3) to (3,)

        # Compute BL and BNL
        for i in range(0, 4):
            b, c, d = H[i]  # Unpack (3,) to scalar
            j = i * 3  # Start index of column

            # Columns of BL
            BL[:, j : j + 3] = np.array(
                [
                    [b, 0, 0],
                    [0, c, 0],
                    [0, 0, d],
                    [c, b, 0],
                    [0, d, c],
                    [d, 0, b],
                ]
            )  # (6, 3)

            # Columns of BNL
            BNL[:, j : j + 3] = np.array(
                [
                    du * b,  # E_XX              (3,)
                    dv * c,  # E_YY              (3,)
                    dw * d,  # E_ZZ              (3,)
                    du * c + dv * b,  # G_XY (2 * E_XY)   (3,)
                    dv * d + dw * c,  # G_YZ (2 * E_YZ)   (3,)
                    du * d + dw * b,  # G_XZ (2 * E_XZ)   (3,)
                ]
            )  # (6, 3)

        B = BL + BNL

        return B

    def _compute_geometric_strain_displacement_matrix(
        self, H: np.ndarray
    ) -> np.ndarray:
        """Computes a geometric strain-displacement matrix `<G>` for a `Tet4` element.

        `<G>` transforms `{u}` into `[l]`.

        Parameters
        ----------
        H : np.ndarray
            Shape function gradient matrix of shape (4, 3).

        Returns
        -------
        G : np.ndarray
            Geometric strain-displacement matrix of shape (9, 12).
        """
        # G matrix (9x12)
        # G transforms nodal displacements into the displacement gradient H = d u / d X
        G = np.zeros((9, 12), dtype=np.float64)
        for i in range(0, 4):
            # i = 0, 1, 2, 3 (node index)
            b, c, d = H[i]  # H[i] is (dN_i/dX, dN_i/dY, dN_i/dZ)
            j = i * 3  # starting column index for G (0, 3, 6, 9)

            # Columns of G
            G[:, j : j + 3] = np.array(
                [
                    [b, 0, 0],
                    [c, 0, 0],
                    [d, 0, 0],
                    [0, b, 0],
                    [0, c, 0],
                    [0, d, 0],
                    [0, 0, b],
                    [0, 0, c],
                    [0, 0, d],
                ]
            )
        return G  # (9, 12)

    def compute_mass_matrix(self, V: float) -> np.ndarray:
        """Computes a mass matrix `[m]` for a `Tet4` element.

        Parameters
        ----------
        V : float
            Element's volume.

        Returns
        -------
        m : np.ndarray
            Mass matrix of shape (12, 12).

        Notes
        -----
        `[m] = ((rho * V) / 20) * [m]`
        """

        rho = self._material.mass_density
        m = ((rho * V) / 20) * np.array(
            [
                [2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2],
            ],
            dtype=np.float64,
        )
        return m

    def compute_linear_stiffness_matrix(self, X: np.ndarray, V: float) -> np.ndarray:
        """Computes a linear stiffness matrix `[k]` for a `Tet4` element.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array of shape (4, 3).
        V : float
            Element's volume.

        Returns
        -------
        k : np.ndarray
            Linear stiffness matrix of shape (12, 12).

        Notes
        -----
        `[k] = ({<B>.T} @ [C] @ <B>) * V`
        """

        H = self._compute_shape_function_gradient_matrix(X)
        B = self._compute_material_strain_displacement_matrix(H)
        C = self._material.compute_constitutive_matrix()
        k = (B.T @ C @ B) * V
        return k

    def compute_nonlinear_stiffness_matrix(
        self, X: np.ndarray, u: np.ndarray, V: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes a tangent stiffness matrix `[ktan]` and internal load vector `{f_int}` for a `Tet4` element.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array of shape (4, 3).
        u : np.ndarray
            Nodal displacements array of shape (4, 3).
        V : float
            Element's volume.

        Returns
        -------
        ktan : np.ndarray
            Tangent stiffness matrix of shape (12, 12).
        fint : np.ndarray
            Internal load vector of shape (12,)

        Notes
        -----
        - `[ktan] = [kmat] + [kgeo]`
        - `{fint} = {<B>.T} @ {S_v} * V`
        """

        H = self._compute_shape_function_gradient_matrix(X)
        F = self._compute_deformation_gradient_matrix(X, u, H)
        B = self._compute_material_strain_displacement_matrix(H, u)
        G = self._compute_geometric_strain_displacement_matrix(H)
        I = np.identity(3)

        C, S = self._material.compute_constitutive_matrix(F)
        S_t = np.kron(S, I)
        S_v = tensor_to_voigt(S)

        kmat = (B.T @ C @ B) * V
        kgeo = (G.T @ S_t @ G) * V

        ktan = kmat + kgeo
        fint = (B.T @ S_v) * V

        return ktan, fint


class Tet4Linear(Element):
    def __init__(self, material: Material):

        # instance
        self._material = material

        # constant
        self._n_dofs_per_node = 3
        self._n_nodes_per_elem = 4
        self._n_dofs_per_elem = self._n_dofs_per_node * self._n_nodes_per_elem
        self._coordinate_shape = (self._n_nodes_per_elem, self._n_dofs_per_node)

        # property
        self._name = "Tet4"

    @property
    def name(self):
        return self._name

    def _get_shape_function_gradient(self, X: np.ndarray) -> np.ndarray:
        """
        Calculates shape function gradient for a Tet4 element.

        This construction, the explicit gradient approach,
        directly computes the gradient of the shape functions
        in physical (global) coordinates using a closed-form formula.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array (4, 3).

        Returns
        -------
        np.ndarray
            Shape function gradient (4, 3).
        """

        """
        shape function:
            N[i](x, y, z) = a[i] + b[i]*x + c[i]*y + d[i]*z
            where N[i] = 1 at node i and 0 at other nodes
        
        gradient of shape function:
            grad(N[i]) = {0, dN[i]/dx, dN[i]/dy, dN[i]/dz}
                       = {0,     b[i],     c[i],     d[i]}
            therefore, it require only b[i], c[i], d[i] to compute the gradients.
        
        shape function can be represented in matrix form involving the Kronecker delta function and matrix A:
            [A] @ {a[i], b[i], c[i], d[i]} = {D[1, i], D[2, i], D[3, i], D[4, i]}
                  {a[i], b[i], c[i], d[i]} = inv([A]) @ {D[1, i], D[2, i], D[3, i], D[4, i]}
            where D[j, i] is the Kronecker delta function, i.e., 1 at node i == j, 0 otherwise,
                i is the local node index,
                and j is the global node index obtained from X.
            for example, in case i == 1,
                {a[i], b[i], c[i], d[i]} = inv([A]) @ {1, 0, 0, 0}
                {a[i], b[i], c[i], d[i]} = {inv([A])[0, 0], inv([A])[1, 0], inv([A])[2, 0], inv([A])[3, 0]}
                a[i] = inv([A])[0, 0]
                b[i] = inv([A])[1, 0] = dN[i]/dx
                c[i] = inv([A])[2, 0] = dN[i]/dy
                d[i] = inv([A])[3, 0] = dN[i]/dz
        """

        A = np.ones((4, 4))
        A[:, 1:] = X
        Ainv = np.linalg.inv(A)
        gradN = Ainv[1:].T  # (3, 4).T -> (4, 3)
        return gradN

    def _get_strain_displacement_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Calculates linear strain-displacement matrix for a Tet4 element.
        This construction, the explicit gradients approach,
        directly computes the gradients of the shape functions
        in physical (global) coordinates using a closed-form formula. [1]_ [2]_

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array (4, 3).

        Returns
        -------
        np.ndarray
            Linear strain-displacement matrix (6, 12).

        References
        ----------
        .. [1] D.L. Logan, "A First Course in the Finite Element Method", 6th edition, 2017
        .. [2] G.R. Liu, "Finite Element Method: A Practical Course", 2nd edition, 2013
        """

        # instantiate
        gradN = self._get_shape_function_gradient(X)  # (3, 4)

        # for a local node i, product of Ainv and D gives a vector of column i,
        # hence, the gradients of shape functions (gradN) can be directly obtained.
        # recall that gradN only coefficient composes of b, c, d,
        # therefore, the linear strain-displacement matrix B can be constructed from b, c, d.
        B = np.zeros((6, 12), dtype=np.float64)
        for i in range(0, 4):
            b, c, d = gradN[i]  # (3,)
            m = i * 3  # start index of column
            B[:, m : m + 3] = np.array(
                [
                    [b, 0, 0],
                    [0, c, 0],
                    [0, 0, d],
                    [c, b, 0],
                    [0, d, c],
                    [d, 0, b],
                ]
            )  # (6, 3)

        return B

    def get_linear_stiffness_matrix(self, X: np.ndarray, V: float) -> np.ndarray:
        """
        Calculates linear stiffness matrix.

        Equations
        ---------
        `[K] = ∫ ( ⌊B⌋.T @ [D] @ ⌊B⌋ ) dV` \n
        `[K] = ( ⌊B⌋.T @ [D] @ ⌊B⌋ ) * V` \n

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array (4, 3).
        V : float
            Volume of the element.

        Returns
        -------
        np.ndarray
            Linear stiffness matrix (12, 12).
        """

        B = self._get_strain_displacement_matrix(X)
        C = self._material.get_constitutive_matrix()
        K = (B.T @ C @ B) * V
        return K

    def compute_mass_matrix(self, V: float) -> np.ndarray:
        """
        Calculates mass matrix.

        Parameters
        ----------
        V : float
            Volume of the element.

        Returns
        -------
        np.ndarray
            Mass matrix (12, 12).
        """
        rho = self._material.mass_density
        M = ((rho * V) / 20) * np.array(
            [
                [2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2],
            ],
            dtype=float,
        )
        return M


class Tet4Nonlinear(Element):
    def __init__(self, material: Material):

        # instance
        self._material = material

        # constant
        self._n_dofs_per_node = 3
        self._n_nodes_per_elem = 4
        self._n_dofs_per_elem = self._n_dofs_per_node * self._n_nodes_per_elem
        self._coordinate_shape = (self._n_nodes_per_elem, self._n_dofs_per_node)

        # property
        self._name = "Tet4"

    @property
    def name(self):
        return self._name

    def _compute_shape_function_gradient_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Calculates shape function gradient for a Tet4 element.

        This construction, the explicit gradient approach,
        directly computes the gradient of the shape functions
        in physical (global) coordinates using a closed-form formula.

        Parameters
        ----------
        X : np.ndarray
            Node coordinates array (4, 3).

        Returns
        -------
        np.ndarray
            Shape function gradient (4, 3).
        """

        # shape function:
        #   N[i](x, y, z) = a[i] + b[i]*x + c[i]*y + d[i]*z
        #   where N[i] = 1 at node i and 0 at other nodes

        # gradient of shape function:
        #   grad(N[i]) = {0, dN[i]/dx, dN[i]/dy, dN[i]/dz}
        #              = {0,     b[i],     c[i],     d[i]}
        #   therefore, it require only b[i], c[i], d[i] to compute the gradients.

        # shape function can be represented in matrix form involving the Kronecker delta function and matrix A:
        #   [A] @ {a[i], b[i], c[i], d[i]} = {D[1, i], D[2, i], D[3, i], D[4, i]}
        #         {a[i], b[i], c[i], d[i]} = inv([A]) @ {D[1, i], D[2, i], D[3, i], D[4, i]}
        #   where D[j, i] is the Kronecker delta function, i.e., 1 at node i == j, 0 otherwise,
        #         i is the local node index,
        #         and j is the global node index obtained from X.
        #   for example, in case i == 1,
        #         {a[i], b[i], c[i], d[i]} = inv([A]) @ {1, 0, 0, 0}
        #         {a[i], b[i], c[i], d[i]} = {inv([A])[0, 0], inv([A])[1, 0], inv([A])[2, 0], inv([A])[3, 0]}
        #         a[i] = inv([A])[0, 0]
        #         b[i] = inv([A])[1, 0] = dN[i]/dx
        #         c[i] = inv([A])[2, 0] = dN[i]/dy
        #         d[i] = inv([A])[3, 0] = dN[i]/dz

        A = np.ones((4, 4), dtype=np.float64)
        A[:, 1:] = X
        Ainv = np.linalg.inv(A)
        H = Ainv[1:].T  # (3, 4).T -> (4, 3)
        return H

    def _compute_displacement_gradient_matrix(
        self, u: np.ndarray, H: np.ndarray
    ) -> np.ndarray:
        """
        Calculates the displacement gradient matrix l.

        Parameters
        ----------
        u_nodes : np.ndarray
            Nodal displacements (4, 3) -> [[u1, v1, w1], [u2, v2, w2], ...]
        H : np.ndarray
            Shape function derivatives (4, 3) -> [[dN1/dX, dN1/dY, dN1/dZ], ...]

        Returns
        -------
        l : np.ndarray
            Displacement gradient (3, 3)
            [[du/dX, du/dY, du/dZ],
            [dv/dX, dv/dY, dv/dZ],
            [dw/dX, dw/dY, dw/dZ]]
        """

        # l = X.T @ H
        # (3, 4) @ (4, 3) -> (3, 3)
        l = u.T @ H

        return l

    def _compute_deformation_gradient_matrix(
        self, X: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        """
        Calculates the deformation gradient.

        Parameters
        ----------
        X : np.ndarray
            Initial node coordinates array (4, 3).
        u : np.ndarray
            Nodal displacements matrix (4, 3).

        Returns
        -------
        np.ndarray
            Deformation gradient matrix (3, 3).
        """

        x = X + u  # (4, 3)
        gradN = self._compute_shape_function_gradient_matrix(X)  # (4, 3)
        F = x.T @ gradN  # (3, 3) = (3, 4) @ (4, 3)
        return F

    def _compute_material_strain_displacement_matrix(
        self, H: np.ndarray, u: np.ndarray
    ) -> np.ndarray:

        # Instantiate
        BL = np.zeros((6, 12), dtype=np.float64)
        BNL = np.zeros((6, 12), dtype=np.float64)
        l = self._compute_displacement_gradient_matrix(u, H)

        # Unpack displacement gradients for readability
        # l11 = du/dX, l12 = du/dY, etc.
        # Bathe notation uses l11 for row 1 col 1
        # l11, l12, l13 = l[0]  # u derivatives
        # l21, l22, l23 = l[1]  # v derivatives
        # l31, l32, l33 = l[2]  # w derivatives
        du, dv, dw = l.T  # Unpack (3, 3) to (3,)

        for i in range(0, 4):
            b, c, d = H[i]  # Unpack (3,) to scalar
            j = i * 3  # Start index of column

            BL[:, j : j + 3] = np.array(
                [
                    [b, 0, 0],
                    [0, c, 0],
                    [0, 0, d],
                    [c, b, 0],
                    [0, d, c],
                    [d, 0, b],
                ]
            )  # (6, 3)

            BNL[:, j : j + 3] = np.array(
                [
                    du * b,  # E_XX              (3,)
                    dv * c,  # E_YY              (3,)
                    dw * d,  # E_ZZ              (3,)
                    du * c + dv * b,  # G_XY (2 * E_XY)   (3,)
                    dv * d + dw * c,  # G_YZ (2 * E_YZ)   (3,)
                    du * d + dw * b,  # G_XZ (2 * E_XZ)   (3,)
                ]
            )  # (6, 3)

        B = BL + BNL

        return B

    def _compute_geometric_strain_displacement_matrix(
        self, H: np.ndarray
    ) -> np.ndarray:
        # G matrix (9x12)
        # G transforms nodal displacements into the displacement gradient H = d u / d X
        G = np.zeros((9, 12), dtype=np.float64)
        for i in range(0, 4):
            # i = 0, 1, 2, 3 (node index)
            b, c, d = H[i]  # H[i] is (dN_i/dX, dN_i/dY, dN_i/dZ)
            j = i * 3  # starting column index for G (0, 3, 6, 9)

            # G matrix structure (block-diagonal of dNi/dXj)
            G[:, j : j + 3] = np.array(
                [
                    [b, 0, 0],
                    [c, 0, 0],
                    [d, 0, 0],
                    [0, b, 0],
                    [0, c, 0],
                    [0, d, 0],
                    [0, 0, b],
                    [0, 0, c],
                    [0, 0, d],
                ]
            )
        return G  # (6, 12)

    def compute_mass_matrix(self, V: float) -> np.ndarray:
        """
        Calculates mass matrix.

        Parameters
        ----------
        V : float
            Volume of the element.

        Returns
        -------
        np.ndarray
            Mass matrix (12, 12).
        """
        rho = self._material.mass_density
        M = ((rho * V) / 20) * np.array(
            [
                [2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0, 1],
                [1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2],
            ],
            dtype=np.float64,
        )
        return M

    def compute_components(self, X: np.ndarray, V: float, u: np.ndarray) -> tuple:

        H = self._compute_shape_function_gradient_matrix(X)
        F = self._compute_deformation_gradient_matrix(X, u)
        J = np.linalg.det(F)
        if J < 0:
            raise ValueError("J is negative")
        B = self._compute_material_strain_displacement_matrix(H, u)
        G = self._compute_geometric_strain_displacement_matrix(H)

        E_t = 0.5 * (F.T @ F - np.identity(3))
        S_t, S_v, C_SE = self._material.S_Sv_and_C(E_t)

        K_mat = B.T @ C_SE @ B * V
        S = np.kron(S_t, np.identity(3))
        K_geo = G.T @ S @ G * V
        K_tan = K_mat + K_geo
        f_int = B.T @ S_v * V

        return K_tan, f_int

    def _get_B_matrix_AMfe(self, B_tilde, F):
        """
        Compute the B-matrix used in Total Lagrangian Finite Elements.

        Parameters
        ----------
        F : ndarray
            deformation gradient (dx_dX)
        B_tilde : ndarray
            Matrix of the spatial derivative of the shape functions: dN_dX

        Returns
        -------
        B : ndarray
            B matrix such that {delta_E} = B @ {delta_u^e}

        Notes
        -----
        When the Voigt notation is used in this Reference, the variables are
        denoted with curly brackets.
        """

        no_of_nodes = B_tilde.shape[0]
        no_of_dims = B_tilde.shape[
            1
        ]  # spatial dofs per node, i.e. 2 for 2D or 3 for 3D
        b = B_tilde
        B = np.zeros((no_of_dims * (no_of_dims + 1) // 2, no_of_nodes * no_of_dims))
        F11 = F[0, 0]
        F12 = F[0, 1]
        F21 = F[1, 0]
        F22 = F[1, 1]

        if no_of_dims == 3:
            F13 = F[0, 2]
            F31 = F[2, 0]
            F23 = F[1, 2]
            F32 = F[2, 1]
            F33 = F[2, 2]

        for i in range(no_of_nodes):
            if no_of_dims == 2:
                B[:, i * no_of_dims : (i + 1) * no_of_dims] = [
                    [F11 * b[i, 0], F21 * b[i, 0]],
                    [F12 * b[i, 1], F22 * b[i, 1]],
                    [F11 * b[i, 1] + F12 * b[i, 0], F21 * b[i, 1] + F22 * b[i, 0]],
                ]
            else:
                B[:, i * no_of_dims : (i + 1) * no_of_dims] = [
                    [F11 * b[i, 0], F21 * b[i, 0], F31 * b[i, 0]],
                    [F12 * b[i, 1], F22 * b[i, 1], F32 * b[i, 1]],
                    [F13 * b[i, 2], F23 * b[i, 2], F33 * b[i, 2]],
                    [
                        F12 * b[i, 2] + F13 * b[i, 1],
                        F22 * b[i, 2] + F23 * b[i, 1],
                        F32 * b[i, 2] + F33 * b[i, 1],
                    ],
                    [
                        F13 * b[i, 0] + F11 * b[i, 2],
                        F23 * b[i, 0] + F21 * b[i, 2],
                        F33 * b[i, 0] + F31 * b[i, 2],
                    ],
                    [
                        F11 * b[i, 1] + F12 * b[i, 0],
                        F21 * b[i, 1] + F22 * b[i, 0],
                        F31 * b[i, 1] + F32 * b[i, 0],
                    ],
                ]
        return B

    def _get_A_matrix(
        self,
        u: np.ndarray,
        H: np.ndarray,
        F: np.ndarray,
    ) -> np.ndarray:
        """
        {B_NL} = [A] @ {G}
        """

        # A matrix (6x9)
        A = np.zeros((6, 9), dtype=np.float64)
        for i in range(0, 3):
            # i = 0, 1, 2 --> x, y, z
            # F[:, i] groups (F1i, F2i, F3i) (i-th column of F)
            b, c, d = F[:, i]

            j = i * 3  # starting column index for A (0, 3, 6)

            # The structure of A ensures that the components of F are correctly
            # transformed into the Green-Lagrange strain components
            A[:, j : j + 3] = np.array(
                [
                    [b, 0, 0],  # E_xx depends on F_x1, F_x2, F_x3
                    [0, c, 0],  # E_yy depends on F_y1, F_y2, F_y3
                    [0, 0, d],  # E_zz depends on F_z1, F_z2, F_z3
                    [0, d, c],  # E_yz
                    [d, 0, b],  # E_xz
                    [c, b, 0],  # E_xy
                ]
            )
        return A

    def get_components_AMfe(self, X: np.ndarray, V: float, u: np.ndarray) -> tuple:

        H = self._compute_shape_function_gradient_matrix(X)
        F = self._compute_deformation_gradient_matrix(X, u)
        J = np.linalg.det(F)
        if J < 0:
            raise ValueError("J is negative")

        B = self._get_B_matrix_AMfe(H, F)

        E_t = 0.5 * (F.T @ F - np.identity(3))
        S_t, S_v, C_SE = self._material.S_Sv_and_C(E_t)

        K_mat = B.T @ C_SE @ B * V

        K_geo_small = H @ S_t @ H.T * V
        K_geo = np.kron(K_geo_small, np.identity(3))

        K_tan = K_mat + K_geo
        f_int = B.T @ S_v * V

        E = np.ones((4, 1)) @ np.array(
            [[E_t[0, 0], E_t[0, 1], E_t[0, 2], E_t[1, 1], E_t[1, 2], E_t[2, 2]]]
        )
        S = np.ones((4, 1)) @ np.array(
            [[S_t[0, 0], S_t[0, 1], S_t[0, 2], S_t[1, 1], S_t[1, 2], S_t[2, 2]]]
        )

        return K_tan, f_int


class Tet4AMfe:
    def __init__(self, material: Material):
        self._material = material

    def volume_by_det(self, X):
        X1, Y1, Z1, X2, Y2, Z2, X3, Y3, Z3, X4, Y4, Z4 = X.flatten()

        det = (
            -X1 * Y2 * Z3
            + X1 * Y2 * Z4
            + X1 * Y3 * Z2
            - X1 * Y3 * Z4
            - X1 * Y4 * Z2
            + X1 * Y4 * Z3
            + X2 * Y1 * Z3
            - X2 * Y1 * Z4
            - X2 * Y3 * Z1
            + X2 * Y3 * Z4
            + X2 * Y4 * Z1
            - X2 * Y4 * Z3
            - X3 * Y1 * Z2
            + X3 * Y1 * Z4
            + X3 * Y2 * Z1
            - X3 * Y2 * Z4
            - X3 * Y4 * Z1
            + X3 * Y4 * Z2
            + X4 * Y1 * Z2
            - X4 * Y1 * Z3
            - X4 * Y2 * Z1
            + X4 * Y2 * Z3
            + X4 * Y3 * Z1
            - X4 * Y3 * Z2
        )

        return det / 6

    def scatter_matrix(self, Mat, ndim):
        """
        Scatter the symmetric (geometric stiffness) matrix to all dofs.

        What is basically done is to perform the np.kron(Mat, eye(ndim))

        Parameters
        ----------
        Mat : ndarray
            Matrix that should be scattered
        ndim : int
            number of dimensions of finite element. If it's a 2D element, ndim=2,
            if 3D, ndim=3

        Returns
        -------
        Mat_scattered : ndarray
            scattered matrix

        """
        dof_small_row = Mat.shape[0]
        dof_small_col = Mat.shape[1]
        # dof_small_row, dof_small_col = np.shape(Mat)
        Mat_scattered = np.zeros((dof_small_row * ndim, dof_small_col * ndim))

        for i in range(dof_small_row):
            for j in range(dof_small_col):
                for k in range(ndim):
                    Mat_scattered[ndim * i + k, ndim * j + k] = Mat[i, j]
        return Mat_scattered

    def compute_B_matrix(self, B_tilde, F):
        """
        Compute the B-matrix used in Total Lagrangian Finite Elements.

        Parameters
        ----------
        F : ndarray
            deformation gradient (dx_dX)
        B_tilde : ndarray
            Matrix of the spatial derivative of the shape functions: dN_dX

        Returns
        -------
        B : ndarray
            B matrix such that {delta_E} = B @ {delta_u^e}

        Notes
        -----
        When the Voigt notation is used in this Reference, the variables are
        denoted with curly brackets.
        """

        no_of_nodes = B_tilde.shape[0]
        no_of_dims = B_tilde.shape[
            1
        ]  # spatial dofs per node, i.e. 2 for 2D or 3 for 3D
        b = B_tilde
        B = np.zeros((no_of_dims * (no_of_dims + 1) // 2, no_of_nodes * no_of_dims))
        F11 = F[0, 0]
        F12 = F[0, 1]
        F21 = F[1, 0]
        F22 = F[1, 1]

        if no_of_dims == 3:
            F13 = F[0, 2]
            F31 = F[2, 0]
            F23 = F[1, 2]
            F32 = F[2, 1]
            F33 = F[2, 2]

        for i in range(no_of_nodes):
            if no_of_dims == 2:
                B[:, i * no_of_dims : (i + 1) * no_of_dims] = [
                    [F11 * b[i, 0], F21 * b[i, 0]],
                    [F12 * b[i, 1], F22 * b[i, 1]],
                    [F11 * b[i, 1] + F12 * b[i, 0], F21 * b[i, 1] + F22 * b[i, 0]],
                ]
            else:
                B[:, i * no_of_dims : (i + 1) * no_of_dims] = [
                    [F11 * b[i, 0], F21 * b[i, 0], F31 * b[i, 0]],
                    [F12 * b[i, 1], F22 * b[i, 1], F32 * b[i, 1]],
                    [F13 * b[i, 2], F23 * b[i, 2], F33 * b[i, 2]],
                    [
                        F12 * b[i, 2] + F13 * b[i, 1],
                        F22 * b[i, 2] + F23 * b[i, 1],
                        F32 * b[i, 2] + F33 * b[i, 1],
                    ],
                    [
                        F13 * b[i, 0] + F11 * b[i, 2],
                        F23 * b[i, 0] + F21 * b[i, 2],
                        F33 * b[i, 0] + F31 * b[i, 2],
                    ],
                    [
                        F11 * b[i, 1] + F12 * b[i, 0],
                        F21 * b[i, 1] + F22 * b[i, 0],
                        F31 * b[i, 1] + F32 * b[i, 0],
                    ],
                ]
        return B

    def get_components(self, X: np.ndarray, V: np.ndarray, u: np.ndarray) -> tuple:
        X1, Y1, Z1, X2, Y2, Z2, X3, Y3, Z3, X4, Y4, Z4 = X.flatten()
        u_mat = u.reshape(-1, 3)
        X_mat = X.reshape(-1, 3)

        det = (
            -X1 * Y2 * Z3
            + X1 * Y2 * Z4
            + X1 * Y3 * Z2
            - X1 * Y3 * Z4
            - X1 * Y4 * Z2
            + X1 * Y4 * Z3
            + X2 * Y1 * Z3
            - X2 * Y1 * Z4
            - X2 * Y3 * Z1
            + X2 * Y3 * Z4
            + X2 * Y4 * Z1
            - X2 * Y4 * Z3
            - X3 * Y1 * Z2
            + X3 * Y1 * Z4
            + X3 * Y2 * Z1
            - X3 * Y2 * Z4
            - X3 * Y4 * Z1
            + X3 * Y4 * Z2
            + X4 * Y1 * Z2
            - X4 * Y1 * Z3
            - X4 * Y2 * Z1
            + X4 * Y2 * Z3
            + X4 * Y3 * Z1
            - X4 * Y3 * Z2
        )

        B0_tilde = (
            1
            / det
            * np.array(
                [
                    [
                        -Y2 * Z3 + Y2 * Z4 + Y3 * Z2 - Y3 * Z4 - Y4 * Z2 + Y4 * Z3,
                        X2 * Z3 - X2 * Z4 - X3 * Z2 + X3 * Z4 + X4 * Z2 - X4 * Z3,
                        -X2 * Y3 + X2 * Y4 + X3 * Y2 - X3 * Y4 - X4 * Y2 + X4 * Y3,
                    ],
                    [
                        Y1 * Z3 - Y1 * Z4 - Y3 * Z1 + Y3 * Z4 + Y4 * Z1 - Y4 * Z3,
                        -X1 * Z3 + X1 * Z4 + X3 * Z1 - X3 * Z4 - X4 * Z1 + X4 * Z3,
                        X1 * Y3 - X1 * Y4 - X3 * Y1 + X3 * Y4 + X4 * Y1 - X4 * Y3,
                    ],
                    [
                        -Y1 * Z2 + Y1 * Z4 + Y2 * Z1 - Y2 * Z4 - Y4 * Z1 + Y4 * Z2,
                        X1 * Z2 - X1 * Z4 - X2 * Z1 + X2 * Z4 + X4 * Z1 - X4 * Z2,
                        -X1 * Y2 + X1 * Y4 + X2 * Y1 - X2 * Y4 - X4 * Y1 + X4 * Y2,
                    ],
                    [
                        Y1 * Z2 - Y1 * Z3 - Y2 * Z1 + Y2 * Z3 + Y3 * Z1 - Y3 * Z2,
                        -X1 * Z2 + X1 * Z3 + X2 * Z1 - X2 * Z3 - X3 * Z1 + X3 * Z2,
                        X1 * Y2 - X1 * Y3 - X2 * Y1 + X2 * Y3 + X3 * Y1 - X3 * Y2,
                    ],
                ]
            )
        )

        # V = abs(det) / 6

        H = u_mat.T @ B0_tilde
        F = H + np.eye(3)
        E_t = 1 / 2 * (H + H.T + H.T @ H)
        S_t, S_v, C_SE = self._material.S_Sv_and_C(E_t)
        B0 = self.compute_B_matrix(B0_tilde, F)
        K_geo_small = B0_tilde @ S_t @ B0_tilde.T * V
        K_geo = self.scatter_matrix(K_geo_small, 3)
        K_mat = B0.T @ C_SE @ B0 * V
        K = K_geo + K_mat
        f = B0.T @ S_v * V
        E = np.ones((4, 1)) @ np.array(
            [[E_t[0, 0], E_t[0, 1], E_t[0, 2], E_t[1, 1], E_t[1, 2], E_t[2, 2]]]
        )
        S = np.ones((4, 1)) @ np.array(
            [[S_t[0, 0], S_t[0, 1], S_t[0, 2], S_t[1, 1], S_t[1, 2], S_t[2, 2]]]
        )

        return (
            B0_tilde,
            H,
            F,
            E_t,
            S_t,
            S_v,
            C_SE,
            B0,
            K_geo_small,
            K_geo,
            K_mat,
            K,
            f,
            E,
            S,
        )
