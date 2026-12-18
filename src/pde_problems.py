"""
src/pde_problems.py - PDE Problem Formulation, Benchmark Generators, and Sparse Assembly.

Part of CR-Adapt (Inertia-Certified Reuse and Repair of GenEO Coarse Spaces).
Provides:
- PDEProblem: 5-point FD with harmonic face averaging and eliminated Dirichlet BCs.
- generate_periodic_medium: Benchmark Case 1 (smooth multiscale periodic).
- generate_high_contrast_inclusions: Benchmark Case 2 (isolated high-contrast inclusions).
- generate_cross_boundary_channels: Benchmark Case 3 (4-connected high-contrast fracture channels).
- generate_lognormal_grf: Benchmark Case 4 (stochastic log-normal GRF).
"""

import warnings
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.mesh import Mesh2D


class PDEProblem:
    """
    Represents the 2D elliptic boundary value problem:
        -\\nabla \\cdot (a(x, y) \\nabla u) = f(x, y) in \\Omega = (0, 1)^2
        u|_{\\partial\\Omega} = 0

    Discretized via 5-point finite differences with harmonic interface transmissibilities
    and eliminated homogeneous Dirichlet boundary conditions.

    Attributes
    ----------
    mesh : Mesh2D
        The fine grid instance.
    coefficient : np.ndarray
        Conductivity field a(x, y) of shape (nx, ny) or (nx+1, ny+1).
    A : scipy.sparse.csr_matrix
        Strictly SPD M-matrix stiffness matrix of shape (N_f, N_f).
    f : np.ndarray
        Right-hand side load vector of shape (N_f,).
    """

    def __init__(
        self,
        mesh: Mesh2D,
        coefficient: np.ndarray,
        rhs_func: str
        | Callable[[np.ndarray, np.ndarray], np.ndarray]
        | np.ndarray
        | float
        | None = None,
    ):
        self._mesh = mesh
        self._nx = mesh.nx
        self._ny = mesh.ny
        self._hx = mesh.hx
        self._hy = mesh.hy
        self._Nf = mesh.num_interior_nodes

        # 1. Validate and store coefficient
        self._coefficient = self._validate_coefficient(coefficient)

        # 2. Assemble stiffness matrix A in CSR format
        self._A = self._assemble_stiffness_matrix()

        # 3. Assemble right-hand side vector f
        self._f = self._assemble_rhs(rhs_func)

    @property
    def mesh(self) -> Mesh2D:
        """Fine grid mesh."""
        return self._mesh

    @property
    def coefficient(self) -> np.ndarray:
        """Diffusion coefficient field."""
        return self._coefficient

    @property
    def A(self) -> sp.csr_matrix:
        """Discrete stiffness matrix on interior nodes (strictly SPD, M-matrix)."""
        return self._A

    @property
    def f(self) -> np.ndarray:
        """Discrete right-hand side load vector on interior nodes."""
        return self._f

    def _validate_coefficient(self, coeff: np.ndarray) -> np.ndarray:
        """Ensures coefficient array is positive and properly dimensioned."""
        coeff = np.asarray(coeff, dtype=np.float64)
        if np.any(coeff <= 0.0):
            raise ValueError(
                f"Coefficient field must be strictly positive, min is {coeff.min():.4e}"
            )
        if np.any(np.isnan(coeff)) or np.any(np.isinf(coeff)):
            raise ValueError("Coefficient field contains NaN or Inf values")

        expected_cell_shape = (self._nx, self._ny)
        expected_node_shape = (self._nx + 1, self._ny + 1)
        if coeff.shape != expected_cell_shape and coeff.shape != expected_node_shape:
            raise ValueError(
                f"Coefficient shape {coeff.shape} must be either cell-centered "
                f"{expected_cell_shape} or node-centered {expected_node_shape}"
            )
        return coeff

    def _assemble_stiffness_matrix(self) -> sp.csr_matrix:
        """
        Vectorized assembly of 5-point FD stiffness matrix with harmonic transmissibility
        and eliminated homogeneous Dirichlet boundary conditions.
        """
        """
        Constructs 5-point finite difference stiffness matrix A_h.

        Mathematical Property:
        A_h is irreducibly diagonally dominant (strictly diagonally dominant on nodes
        adjacent to the Dirichlet boundary, with zero row-sums on interior nodes),
        guaranteeing strict symmetric positive definiteness (SPD) and M-matrix status.
        """
        nx, ny = self._nx, self._ny
        hx, hy = self._hx, self._hy
        Mx, My = nx - 1, ny - 1
        Nf = self._Nf

        # If cell-centered coefficient of shape (nx, ny) is supplied,
        # convert to node grid (nx+1, ny+1) via harmonic 4-cell averaging with edge padding
        if self._coefficient.shape == (nx, ny):
            inv_c = 1.0 / self._coefficient
            inv_pad = np.pad(inv_c, 1, mode="edge")
            a_node = 4.0 / (
                inv_pad[:-1, :-1]
                + inv_pad[1:, :-1]
                + inv_pad[:-1, 1:]
                + inv_pad[1:, 1:]
            )
        else:
            a_node = self._coefficient

        # Harmonic interface transmissibilities
        # Tx: horizontal edges across columns (nx, ny+1)
        Tx = (
            (2.0 * a_node[:-1, :] * a_node[1:, :])
            / (a_node[:-1, :] + a_node[1:, :])
            / (hx**2)
        )
        # Ty: vertical edges across rows (nx+1, ny)
        Ty = (
            (2.0 * a_node[:, :-1] * a_node[:, 1:])
            / (a_node[:, :-1] + a_node[:, 1:])
            / (hy**2)
        )

        # Stencil couplings for interior nodes (Mx, My)
        TE = Tx[1:nx, 1:ny]  # East face
        TW = Tx[0 : nx - 1, 1:ny]  # West face
        TN = Ty[1:nx, 1:ny]  # North face
        TS = Ty[1:nx, 0 : ny - 1]  # South face
        diag_vals = (TE + TW + TN + TS).ravel()

        # Interior node index mapping (C-order matching mesh.get_node_index)
        node_map = np.arange(Nf, dtype=np.int32).reshape((Mx, My))

        # Horizontal internal connections (i0 from 0 to Mx-2)
        u_x = node_map[:-1, :].ravel()
        v_x = node_map[1:, :].ravel()
        w_x = TE[:-1, :].ravel()

        # Vertical internal connections (j0 from 0 to My-2)
        u_y = node_map[:, :-1].ravel()
        v_y = node_map[:, 1:].ravel()
        w_y = TN[:, :-1].ravel()

        # Concatenate COO entries
        rows = np.concatenate([node_map.ravel(), u_x, v_x, u_y, v_y])
        cols = np.concatenate([node_map.ravel(), v_x, u_x, v_y, u_y])
        data = np.concatenate([diag_vals, -w_x, -w_x, -w_y, -w_y])

        A = sp.coo_matrix((data, (rows, cols)), shape=(Nf, Nf)).tocsr()
        return A

    def _assemble_rhs(self, rhs_func) -> np.ndarray:
        """Assembles discrete load vector on interior nodes."""
        Nf = self._Nf
        if rhs_func is None:
            return np.ones(Nf, dtype=np.float64)

        if isinstance(rhs_func, np.ndarray):
            f_arr = rhs_func.ravel().astype(np.float64)
            if len(f_arr) != Nf:
                raise ValueError(
                    f"RHS array length {len(f_arr)} does not match interior DOFs {Nf}"
                )
            return f_arr

        if isinstance(rhs_func, str):
            if rhs_func == "constant":
                return np.ones(Nf, dtype=np.float64)
            if rhs_func in ("sine", "sin"):
                X_int, Y_int = self._mesh.interior_node_coords()
                return (np.sin(np.pi * X_int) * np.sin(np.pi * Y_int)).ravel()
            raise ValueError(f"Unsupported rhs_func string: {rhs_func}")

        if isinstance(rhs_func, (int, float)):
            return np.full(Nf, float(rhs_func), dtype=np.float64)

        if callable(rhs_func):
            X_int, Y_int = self._mesh.interior_node_coords()
            val = rhs_func(X_int, Y_int)
            return np.asarray(val, dtype=np.float64).ravel()

        raise ValueError(f"Unsupported rhs_func specification: {rhs_func}")

    def solve_reference(self) -> np.ndarray:
        """
        Solves the linear system A * u = f using high-accuracy sparse direct factorization.
        Uses SuperLU via scipy.sparse.linalg.spsolve.
        """
        u = spla.spsolve(self._A, self._f)
        f_norm = np.linalg.norm(self._f)
        if f_norm > 1e-14:
            rel_res = np.linalg.norm(self._A @ u - self._f) / f_norm
            if rel_res > 1e-6:
                warnings.warn(
                    f"Reference direct solve relative residual {rel_res:.2e} exceeds threshold 1e-6"
                )
        return u

    def solve_direct(self) -> np.ndarray:
        """Alias for solve_reference for convenience."""
        return self.solve_reference()


def generate_periodic_medium(
    mesh: Mesh2D, epsilon: float = 0.1, warn_nyquist: bool = True
) -> np.ndarray:
    """
    Benchmark Case 1: Periodic high-frequency coefficient field.
    a_eps(x, y) = 1.0 / (2 + sin(2*pi*x / eps) * cos(2*pi*y / eps)).

    Analytical bounds: 1/3 <= a <= 1.0, contrast ratio = 3.0.
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")

    if warn_nyquist and (mesh.nx < 2.0 / epsilon or mesh.ny < 2.0 / epsilon):
        warnings.warn(
            f"Grid resolution ({mesh.nx}, {mesh.ny}) is below Nyquist limit for epsilon={epsilon}"
        )

    Xc, Yc = mesh.cell_centers()
    denom = 2.0 + np.sin((2.0 * np.pi / epsilon) * Xc) * np.cos(
        (2.0 * np.pi / epsilon) * Yc
    )
    return 1.0 / denom


def generate_high_contrast_inclusions(
    mesh: Mesh2D,
    contrast: float = 1e4,
    num_inclusions: int = 5,
    geometry: str = "canonical",
    seed: int = 42,
) -> np.ndarray:
    """
    Benchmark Case 2: High-contrast isolated inclusions.
    Background conductivity = 1.0, inclusion conductivity = contrast.
    """
    if contrast <= 0.0:
        raise ValueError(f"contrast must be positive, got {contrast}")
    if num_inclusions < 1:
        raise ValueError(f"num_inclusions must be >= 1, got {num_inclusions}")

    Xc, Yc = mesh.cell_centers()
    mask = np.zeros(Xc.shape, dtype=bool)

    if geometry == "canonical":
        if num_inclusions >= 16:
            # Regular 4x4 grid of 16 canonical circular inclusions
            grid_coords = [0.20, 0.40, 0.60, 0.80]
            centers = [(x, y) for x in grid_coords for y in grid_coords]
            r = 0.05
            for cx, cy in centers[:num_inclusions]:
                mask |= (Xc - cx) ** 2 + (Yc - cy) ** 2 <= r**2
        else:
            # 4 circular inclusions
            circles = [
                (0.25, 0.25, 0.08),
                (0.75, 0.25, 0.08),
                (0.25, 0.75, 0.08),
                (0.75, 0.75, 0.08),
            ]
            for cx, cy, r in circles[: max(0, num_inclusions - 1)]:
                mask |= (Xc - cx) ** 2 + (Yc - cy) ** 2 <= r**2
            # 1 central rectangular inclusion
            if num_inclusions >= 5:
                mask |= (np.abs(Xc - 0.50) <= 0.08) & (np.abs(Yc - 0.50) <= 0.08)
    elif geometry == "random":
        rng = np.random.default_rng(seed)
        placed_circles = []
        max_attempts = 1000
        for _ in range(num_inclusions):
            for _ in range(max_attempts):
                r = rng.uniform(0.04, 0.07)
                cx = rng.uniform(r + 0.05, 1.0 - r - 0.05)
                cy = rng.uniform(r + 0.05, 1.0 - r - 0.05)
                # Check overlap
                overlap = any(
                    np.hypot(cx - ox, cy - oy) < (r + orad + 0.03)
                    for ox, oy, orad in placed_circles
                )
                if not overlap:
                    placed_circles.append((cx, cy, r))
                    mask |= (Xc - cx) ** 2 + (Yc - cy) ** 2 <= r**2
                    break
    else:
        raise ValueError(f"Unknown geometry: {geometry}")

    return np.where(mask, contrast, 1.0)


def generate_cross_boundary_channels(
    mesh: Mesh2D,
    contrast: float = 1e4,
    channel_width: int = 2,
    num_channels: int = 1,
    boundary_buffer: float = 0.05,
) -> np.ndarray:
    """
    Benchmark Case 3: High-conductivity cross-boundary channels.
    Guarantees strict 4-connectivity without diagonal necking.
    Primary serpentine channel crosses <= 20% coarse blocks on 8x8 coarse grids.
    boundary_buffer parameter defines domain padding preserving Dirichlet boundary conditioning.
    """
    if contrast <= 0.0:
        raise ValueError(f"contrast must be positive, got {contrast}")
    if channel_width < 1:
        raise ValueError(f"channel_width must be >= 1, got {channel_width}")

    nx, ny = mesh.nx, mesh.ny
    hx, hy = mesh.hx, mesh.hy
    xc, yc = mesh.xc, mesh.yc

    mask = np.zeros((nx, ny), dtype=bool)
    half_w = channel_width // 2
    rem = channel_width % 2

    # Channel 1: Horizontal serpentine y_c(x) = 0.35 + 0.12 * sin(3 * pi * x)
    valid_cols = np.where((xc >= boundary_buffer) & (xc <= 1.0 - boundary_buffer))[0]
    if len(valid_cols) > 0:
        y_vals = 0.35 + 0.12 * np.sin(3.0 * np.pi * xc[valid_cols])
        j_centers = np.clip(np.round(y_vals / hy - 0.5).astype(int), 0, ny - 1)
        for idx, col in enumerate(valid_cols):
            jc = j_centers[idx]
            j_min = max(0, jc - half_w)
            j_max = min(ny - 1, jc + half_w + rem - 1)
            mask[col, j_min : j_max + 1] = True
            # Bridge vertical step to guarantee 4-connectivity
            if idx > 0:
                jc_prev = j_centers[idx - 1]
                s_min = max(0, min(jc, jc_prev) - half_w)
                s_max = min(ny - 1, max(jc, jc_prev) + half_w + rem - 1)
                mask[col, s_min : s_max + 1] = True
                mask[valid_cols[idx - 1], s_min : s_max + 1] = True

    # Channel 2: Vertical serpentine x_c(y) = 0.65 + 0.10 * cos(3 * pi * y)
    if num_channels >= 2:
        valid_rows = np.where((yc >= boundary_buffer) & (yc <= 1.0 - boundary_buffer))[0]
        if len(valid_rows) > 0:
            x_vals = 0.65 + 0.10 * np.cos(3.0 * np.pi * yc[valid_rows])
            i_centers = np.clip(np.round(x_vals / hx - 0.5).astype(int), 0, nx - 1)
            for idx, row in enumerate(valid_rows):
                ic = i_centers[idx]
                i_min = max(0, ic - half_w)
                i_max = min(nx - 1, ic + half_w + rem - 1)
                mask[i_min : i_max + 1, row] = True
                # Bridge horizontal step to guarantee 4-connectivity
                if idx > 0:
                    ic_prev = i_centers[idx - 1]
                    s_min = max(0, min(ic, ic_prev) - half_w)
                    s_max = min(nx - 1, max(ic, ic_prev) + half_w + rem - 1)
                    mask[s_min : s_max + 1, row] = True
                    mask[s_min : s_max + 1, valid_rows[idx - 1]] = True

    return np.where(mask, contrast, 1.0)


def generate_lognormal_grf(
    mesh: Mesh2D,
    correlation_length: float = 0.2,
    sigma: float = 1.5,
    seed: int = 42,
    method: str = "circulant",
    covariance_type: str = "squared_exponential",
) -> np.ndarray:
    """
    Benchmark Case 4: Random log-normal Gaussian Random Field.
    a(x, y) = exp(g(x, y)), where g is a stationary Gaussian field with
    covariance C(r).

    Parameters:
    - covariance_type: 'squared_exponential' (C^inf smooth) or 'exponential' (C^0 rough).
    - method:
      * 'circulant': 2D FFT circulant embedding on 2*nx x 2*ny torus (exact & non-periodic on [0, 1]^2).
      * 'spectral': Direct spectral Fourier synthesis.
    """
    if correlation_length <= 0.0:
        raise ValueError(
            f"correlation_length must be positive, got {correlation_length}"
        )
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    nx, ny = mesh.nx, mesh.ny
    hx, hy = mesh.hx, mesh.hy
    rng = np.random.default_rng(seed)

    if method == "circulant":
        Mx, My = 2 * nx, 2 * ny
        rx = np.minimum(np.arange(Mx), Mx - np.arange(Mx)) * hx
        ry = np.minimum(np.arange(My), My - np.arange(My)) * hy
        RX, RY = np.meshgrid(rx, ry, indexing="ij")
        R2 = RX**2 + RY**2
        if covariance_type == "exponential":
            R = np.sqrt(R2)
            C = (sigma**2) * np.exp(-R / correlation_length)
        else:
            C = (sigma**2) * np.exp(-R2 / (2.0 * correlation_length**2))

        # 2D FFT to compute circulant eigenvalues
        Lambda = np.fft.fft2(C).real
        Lambda = np.maximum(Lambda, 0.0)

        # Complex Gaussian noise
        Z = (
            rng.standard_normal((Mx, My)) + 1j * rng.standard_normal((Mx, My))
        ) / np.sqrt(2.0)
        W = np.fft.ifft2(np.sqrt(Lambda) * Z) * np.sqrt(Mx * My)

        g = W[:nx, :ny].real
    elif method == "spectral":
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=hx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=hy)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        K2 = KX**2 + KY**2
        S = (
            2.0
            * np.pi
            * (sigma**2)
            * (correlation_length**2)
            * np.exp(-0.5 * (correlation_length**2) * K2)
        )
        xi = rng.standard_normal((nx, ny))
        xi_hat = np.fft.fft2(xi)
        g_hat = np.sqrt(S / (hx * hy)) * xi_hat
        g = np.fft.ifft2(g_hat).real
    else:
        raise ValueError(f"Unknown method: {method}")

    # Standardize to exact target sigma and zero mean
    g_std = np.std(g)
    if g_std > 1e-12:
        g = (g - np.mean(g)) * (sigma / g_std)
    else:
        g = g - np.mean(g)

    return np.exp(g)


def generate_percolation_bridge_pair(
    mesh: Mesh2D,
    contrast: float = 1e6,
    bridge_contrast: float = 1.5e4,
    n_sub: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs an adversarial percolation / thin-fracture breakthrough pair (a_prev, a_curr)
    on node-centered grid (nx+1, ny+1) for Experiment E11:
      - In a_prev: every subdomain contains an interior high-contrast plate (a = contrast = 1e6)
        disjoint from subdomain boundaries (setting ||A_i^(k-1)||_F ~ O(contrast)).
      - In a_curr: thin 1-node-wide high-conductivity fractures (a = bridge_contrast = 1.5e4)
        open across the interior vertical interfaces in the middle subdomain rows (affecting
        8 middle subdomains directly and inducing tiny ~2e-5% overlap-halo perturbations on
        the 4 adjacent top-row subdomains, while leaving the 4 bottom-row subdomains untouched).
    Consequence:
      - Local relative Frobenius change ||A_i^(k) - A_i^(k-1)||_F / ||A_i^(k-1)||_F < 1.5%
        (silent false negative for heuristic coefficient-norm triggers with delta >= 2%),
      - Yet brand-new high-contrast interface eigenmodes (lambda >> tau) emerge orthogonal
        to the constant kernel, causing heuristic reuse to degrade by >4-6x in PCG iterations,
        whereas CR-Adapt surgically detects and repairs ONLY the fractured subdomains (0 FN)
        and preserves contrast-independent convergence (~17 iterations).
    """
    nx, ny = mesh.nx, mesh.ny
    a_prev = np.ones((nx + 1, ny + 1), dtype=np.float64)

    step_x = nx // n_sub
    step_y = ny // n_sub

    # 1. Interior high-contrast plates inside every subdomain (away from overlap & fracture rows)
    for ix in range(n_sub):
        x0 = ix * step_x + max(3, step_x // 4)
        x1 = (ix + 1) * step_x - max(2, step_x // 5)
        for iy in range(n_sub):
            y0 = iy * step_y + max(3, step_y // 4)
            y1 = iy * step_y + max(y0 - iy * step_y + 2, step_y // 2)
            a_prev[x0:x1, y0:y1] = float(contrast)

    # 2. Thin parallel fractures piercing vertical interfaces in rows iy = 1..n_sub-2 (or all rows if n_sub<=2)
    a_curr = a_prev.copy()
    fracture_rows = list(range(1, n_sub - 1)) if n_sub >= 3 else list(range(n_sub))
    for iy in fracture_rows:
        for frac_rel in (0.62, 0.75, 0.88):
            yb = int(iy * step_y + frac_rel * step_y)
            if 2 <= yb <= ny - 2:
                a_curr[2 : nx - 1, yb] = np.maximum(a_curr[2 : nx - 1, yb], float(bridge_contrast))

    return a_prev, a_curr
