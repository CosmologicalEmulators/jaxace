# Optional JAX 64-bit precision configuration
# Users can set this before importing jaxace if they want 64-bit precision:
# import jax
# jax.config.update('jax_enable_x64', True)

import os
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional, Union

import jax
import jax.numpy as jnp

# Allow user to configure precision via environment variable
if os.environ.get("JAXACE_ENABLE_X64", "true").lower() == "true":
    try:
        jax.config.update("jax_enable_x64", True)
    except RuntimeError:
        # Config already set, that's fine
        pass

__all__ = [
    "w0waCDMCosmology",
    "a_z",
    "E_a",
    "E_z",
    "dlogEdloga",
    "Ωm_a",
    "Ωm_a_total",
    "D_z",
    "f_z",
    "D_f_z",
    "r̃_z",
    "d̃M_z",
    "d̃A_z",
    "r_z",
    "dM_z",
    "dA_z",
    "ρc_z",
    "Ωtot_z",
    "dL_z",
    "S_of_K",
]


# ============================================================================
# Gauss-Legendre Quadrature Utilities
# ============================================================================


def gauss_legendre(n: int, dtype=jnp.float64):
    """
    Compute Gauss-Legendre quadrature nodes and weights for n points.

    Uses eigenvalue decomposition of the Jacobi matrix for Legendre polynomials
    to compute nodes and weights. This is a pure JAX implementation that doesn't
    rely on numpy.

    Parameters:
    -----------
    n : int
        Number of quadrature points
    dtype : dtype, optional
        Data type for computation (default: jnp.float64)

    Returns:
    --------
    tuple of (nodes, weights)
        nodes: array of shape (n,) with quadrature nodes in [-1, 1]
        weights: array of shape (n,) with corresponding weights
    """
    # Jacobi matrix for Legendre: alpha_k = 0, beta_k = k^2 / (4k^2 - 1)
    k = jnp.arange(1, n, dtype=dtype)
    off = k / jnp.sqrt(4 * k * k - 1)  # sqrt(beta_k)
    J = jnp.diag(off, 1) + jnp.diag(off, -1)
    evals, evecs = jnp.linalg.eigh(J)
    x = evals  # nodes in [-1, 1]
    w = 2.0 * (evecs[0, :] ** 2)  # weights
    return x, w


def map_to_interval(x: jnp.ndarray, w: jnp.ndarray, a: float, b: float):
    """
    Map Gauss-Legendre nodes and weights from [-1, 1] to [a, b].

    Parameters:
    -----------
    x : jnp.ndarray
        Quadrature nodes on [-1, 1]
    w : jnp.ndarray
        Quadrature weights on [-1, 1]
    a : float
        Lower bound of target interval
    b : float
        Upper bound of target interval

    Returns:
    --------
    tuple of (mapped_nodes, mapped_weights)
        Nodes and weights transformed to interval [a, b]
    """
    xm = 0.5 * (b + a)
    xr = 0.5 * (b - a)
    return xm + xr * x, xr * w


# Pre-compute quadrature points for commonly used sizes (at module load time)
# This avoids tracer leaks inside JAX transformations
_GL_CACHE = {n: gauss_legendre(n) for n in [3, 5, 7, 9, 15, 25, 100]}


def _get_gl_points(n: int):
    """Get Gauss-Legendre points, using pre-computed cache when available."""
    if n in _GL_CACHE:
        return _GL_CACHE[n]
    # If not cached, compute on the fly (may cause issues in JIT)
    return gauss_legendre(n)


def _check_nan_inputs(*args):
    """
    Check if any input contains NaN using JAX-compatible operations.

    Returns:
        Boolean array indicating if any input has NaN
    """
    has_nan = False
    for arg in args:
        if arg is not None:
            arg_array = jnp.asarray(arg)
            # For scalars, check if NaN
            if arg_array.ndim == 0:
                has_nan = has_nan | jnp.isnan(arg_array)
            else:
                # For arrays, return element-wise NaN check
                # We'll handle this differently in each function
                pass
    return has_nan


def _get_nan_mask(*args):
    """
    Get element-wise NaN mask for arrays.

    Returns:
        Boolean array with True where any input has NaN
    """
    nan_mask = None
    for arg in args:
        if arg is not None:
            arg_array = jnp.asarray(arg)
            if arg_array.ndim > 0:
                if nan_mask is None:
                    nan_mask = jnp.isnan(arg_array)
                else:
                    nan_mask = nan_mask | jnp.isnan(arg_array)
    return nan_mask


def _propagate_nan_result(has_nan, result, reference_input):
    """
    Propagate NaN if needed using JAX-compatible operations.

    Args:
        has_nan: Boolean indicating if NaN should be propagated
        result: The computed result
        reference_input: An input to get the shape from

    Returns:
        Result or NaN with appropriate shape
    """
    nan_value = jnp.full_like(reference_input, jnp.nan, dtype=result.dtype)
    return jnp.where(has_nan, nan_value, result)


def _handle_infinite_params(value, param_name="parameter"):
    """
    Handle infinite parameter values gracefully.

    Args:
        value: Parameter value to check
        param_name: Name of parameter for documentation

    Returns:
        Processed value (may return NaN for problematic infinities)
    """
    value_array = jnp.asarray(value)

    # Check for positive infinity - often problematic
    is_pos_inf = jnp.isposinf(value_array)

    # Return NaN for positive infinity in most cosmological parameters.  Keep
    # the Python branch dependent only on the static parameter name: branching
    # on `jnp.any(is_pos_inf)` attempts to convert traced array data to a host
    # bool under jit/grad.
    if param_name in ["Ωcb0", "h", "mν"]:
        return jnp.where(is_pos_inf, jnp.nan, value_array)

    return value_array


@dataclass
class w0waCDMCosmology:
    ln10As: float
    ns: float
    h: float
    omega_b: float
    omega_c: float
    omega_k: float = 0.0
    m_nu: float = 0.0
    w0: float = -1.0
    wa: float = 0.0
    n_massless_nu: int = 0

    def E_a(self, a: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Dimensionless Hubble parameter E(a) = H(a)/H0."""
        Ωcb0 = (self.omega_b + self.omega_c) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return E_a(a, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def E_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Dimensionless Hubble parameter E(z) = H(z)/H0."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return E_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def Ωm_a(self, a: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Matter density parameter Ωₘ(a) at scale factor a."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return Ωm_a(a, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def r̃_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Dimensionless comoving distance r̃(z)."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return r̃_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def d̃M_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Dimensionless transverse comoving distance d̃M(z)."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return d̃M_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def d̃A_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Dimensionless angular diameter distance d̃A(z)."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return d̃A_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def r_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Line-of-sight comoving distance in Mpc."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return r_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def dM_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Transverse comoving distance in Mpc (affected by curvature)."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return dM_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def dA_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Angular diameter distance in Mpc."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return dA_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def D_z(
        self, z: Union[float, jnp.ndarray], species: str = "cb"
    ) -> Union[float, jnp.ndarray]:
        """
        Linear growth factor D(z).

        ``species``: ``"cb"`` (default, cold + baryon source, Effort.jl
        convention) or ``"m"`` (mass-induced neutrino source approximation).
        Neither is full scale-dependent perturbation growth. See :func:`growth_solver`.
        """
        Ωcb0 = (self.omega_b + self.omega_c) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return D_z(
            z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            species=species, n_massless_ν=self.n_massless_nu,
        )

    def f_z(
        self, z: Union[float, jnp.ndarray], species: str = "cb"
    ) -> Union[float, jnp.ndarray]:
        """
        Growth rate f(z) = d log D / d log a.

        ``species``: ``"cb"`` (default, cold + baryon source, Effort.jl
        convention) or ``"m"`` (total matter source including the true
        massive-neutrino density). See :func:`growth_solver`.
        """
        Ωcb0 = (self.omega_b + self.omega_c) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return f_z(
            z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            species=species, n_massless_ν=self.n_massless_nu,
        )

    def D_f_z(
        self, z: Union[float, jnp.ndarray], species: str = "cb"
    ) -> Union[float, jnp.ndarray]:
        """
        Linear growth factor and growth rate (D(z), f(z)).

        ``species``: ``"cb"`` (default, cold + baryon source, Effort.jl
        convention) or ``"m"`` (total matter source including the true
        massive-neutrino density). See :func:`growth_solver`.
        """
        Ωcb0 = (self.omega_b + self.omega_c) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return D_f_z(
            z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            species=species, n_massless_ν=self.n_massless_nu,
        )

    def ρc_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Critical density at redshift z in M☉/Mpc³."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return ρc_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def dL_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Luminosity distance at redshift z in Mpc."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        Ωk0 = self.omega_k / self.h**2
        return dL_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa, Ωk0=Ωk0,
            n_massless_ν=self.n_massless_nu)

    def Ωtot_z(self, z: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
        """Total density parameter at redshift z (always 1.0 for flat universe)."""
        Ωcb0 = (self.omega_c + self.omega_b) / self.h**2
        return Ωtot_z(z, Ωcb0, self.h, mν=self.m_nu, w0=self.w0, wa=self.wa)


@jax.jit
def a_z(z):
    return 1.0 / (1.0 + z)


@jax.jit
def rhoDE_a(a, w0, wa):
    """
    Dark energy density as a function of scale factor.

    The dark energy density evolution is given by:

    $$\\rho_{\\mathrm{DE}}(a) / \\rho_{\\mathrm{DE}}(a=1) = a^{-3(1 + w_0 + w_a)} \\exp(3w_a(a-1))$$

    where the equation of state is:

    $$w(a) = w_0 + w_a(1-a)$$

    Returns:
        Dark energy density. Handles extreme w0/wa values by returning NaN for unphysical results.
    """
    # Check for infinite w0 or wa
    is_inf_w0 = jnp.isinf(w0)
    is_inf_wa = jnp.isinf(wa)

    # Calculate exponent
    exponent = -3.0 * (1.0 + w0 + wa)

    # For infinite w0, return NaN
    # This is a physically problematic case
    result = jnp.power(a, exponent) * jnp.exp(3.0 * wa * (a - 1.0))

    # Return NaN for infinite inputs or non-finite results
    return jnp.where(is_inf_w0 | is_inf_wa | ~jnp.isfinite(result), jnp.nan, result)


@jax.jit
def rhoDE_z(z, w0, wa):
    return jnp.power(1.0 + z, 3.0 * (1.0 + w0 + wa)) * jnp.exp(
        -3.0 * wa * z / (1.0 + z)
    )


@jax.jit
def drhoDE_da(a, w0, wa):
    return 3.0 * (-(1.0 + w0 + wa) / a + wa) * rhoDE_a(a, w0, wa)


@jax.jit
def gety(
    m_nu: Union[float, jnp.ndarray],
    a: Union[float, jnp.ndarray],
    kB: float = 8.617342e-5,
    T_nu: float = 0.71611 * 2.7255,
) -> Union[float, jnp.ndarray]:
    """
    Compute dimensionless neutrino parameter y = m_nu * a / (kB * T_nu)
    Matches Effort.jl's _get_y function exactly.
    """
    return m_nu * a / (kB * T_nu)


# Fermi-Dirac integrals F(y) = ∫ x² sqrt(x²+y²) / (e^x+1) dx and its y-derivative
# are evaluated by the trapezoid rule in s = ln x on the fixed nodes
# s_i = _FD_LOG_X_MIN + i * _FD_STEP, i = 0 .. _FD_NODES-1.
#
# In s the integrand is analytic in the strip |Im s| < π/2 for every y: its
# singularities, x = ±iy (branch points) and x = iπ(2k+1) (poles of the Fermi
# factor), all lie on Im s = π/2. The trapezoid error is then O(exp(-π²/step)),
# 1e-17 for step 0.25, and the integrand decays like e^{3s} below and
# double-exponentially above, so truncating the nodes costs only
# ~x_min²/3 ≈ 1e-11 relative (dF/dy at small y) and e^{-x_max} ≈ 1e-19.
# Against 30-digit mpmath quadrature over 0 <= y <= 4000 (mν <= 0.5 eV at a <= 1.01
# gives y <= 3003) the relative error of F is <= 1e-13 and of dF/dy <= 1e-11.
_FD_STEP = 0.25
_FD_LOG_X_MIN = -12.0
_FD_NODES = 64
_FD_X = jnp.exp(_FD_LOG_X_MIN + _FD_STEP * jnp.arange(_FD_NODES))
# trapezoid weights including the Jacobian dx = x ds and the y-independent factors
_FD_W = _FD_STEP * _FD_X**3 / (jnp.exp(_FD_X) + 1.0)


def F(y: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
    """
    Fermi-Dirac integral F(y) = ∫₀^∞ x² sqrt(x²+y²) / (e^x+1) dx.

    Fixed-node quadrature, exact derivative is :func:`dFdy`.
    """
    y = jnp.asarray(y, dtype=jnp.result_type(y, jnp.float64))[..., None]
    return jnp.sum(_FD_W * jnp.sqrt(_FD_X**2 + y**2), axis=-1)


# F(0) from the same quadrature as every massive species, so that a massless
# species counted here equals one passed with m = 0 to rounding. It differs
# from the exact 7π⁴/120 by 9e-14 relative, inside the accuracy quoted for F.
_F_MASSLESS = float(F(0.0))


def dFdy(y: Union[float, jnp.ndarray]) -> Union[float, jnp.ndarray]:
    """
    Derivative dF/dy = ∫₀^∞ x² y / (sqrt(x²+y²) (e^x+1)) dx.

    Same nodes as :func:`F`, so it equals the derivative of the quadrature of F.
    """
    y = jnp.asarray(y, dtype=jnp.result_type(y, jnp.float64))[..., None]
    return jnp.sum(_FD_W * y / jnp.sqrt(_FD_X**2 + y**2), axis=-1)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def ΩνE2(
    a: Union[float, jnp.ndarray],
    Ωγ0: Union[float, jnp.ndarray],
    m_nu: Union[float, jnp.ndarray],
    N_eff: Union[float, jnp.ndarray],
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Neutrino energy density parameter following Effort.jl exactly.

    $$\\Omega_\\nu(a) \\cdot E^2(a) = \\frac{15}{\\pi^4} \\Gamma_\\nu^4 \\frac{\\Omega_{\\gamma,0}}{a^4} \\sum_i F(y_i)$$

    where:

    - $\\Gamma_\\nu = (4/11)^{1/3} \\cdot (N_{\\mathrm{eff}}/3)^{1/4}$
    - $y_i = m_{\\nu,i} a / (k_{\\mathrm{B}} T_\\nu)$ is the dimensionless neutrino parameter
    - $F(y)$ is the Fermi-Dirac integral ratio

    ``m_nu`` holds the masses of the massive species (one scalar mass, or an
    array with one entry per species). ``n_massless_ν`` is a static count of
    additional massless species, each contributing the constant F(0)
    (``_F_MASSLESS``). Passing ``[m, 0, 0]`` with ``n_massless_ν=0`` is equivalent to ``m``
    with ``n_massless_ν=2`` but integrates the two massless species.

    Returns:
        Neutrino energy density parameter times E²(a).
    """
    # Physics constants (exact match with Effort.jl)
    kB = 8.617342e-5  # Boltzmann constant in eV/K
    T_nu = 0.71611 * 2.7255  # Neutrino temperature in K (matches Effort.jl)

    # Gamma factor (exact match with Effort.jl)
    Gamma_nu = jnp.power(4.0 / 11.0, 1.0 / 3.0) * jnp.power(N_eff / 3.0, 1.0 / 4.0)

    # Handle both single mass and array of masses
    m_nu_array = jnp.asarray(m_nu)
    if m_nu_array.ndim == 0:
        # Single mass case
        y = m_nu_array * a / (kB * T_nu)
        sum_F = F(y)
    else:
        # Multiple masses case (sum over species)
        def compute_F_for_mass(mass):
            y = mass * a / (kB * T_nu)
            return F(y)

        F_values = jax.vmap(compute_F_for_mass)(m_nu_array)
        sum_F = jnp.sum(F_values, axis=0)

    # Massless species contribute the constant F(0), no per-call quadrature
    sum_F = sum_F + n_massless_ν * _F_MASSLESS

    # Exact Effort.jl formula: 15/π^4 * Γν^4 * Ωγ0/a^4 * sum_F
    result = (
        (15.0 / jnp.pi**4)
        * jnp.power(Gamma_nu, 4.0)
        * Ωγ0
        * jnp.power(a, -4.0)
        * sum_F
    )

    return result


@partial(jax.jit, static_argnames=("n_massless_ν",))
def dΩνE2da(
    a: Union[float, jnp.ndarray],
    Ωγ0: Union[float, jnp.ndarray],
    m_nu: Union[float, jnp.ndarray],
    N_eff: Union[float, jnp.ndarray],
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    # Use JAX autodiff for guaranteed consistency
    def energydensity_for_diff(a_val):
        return ΩνE2(a_val, Ωγ0, m_nu, N_eff, n_massless_ν)

    # Handle both scalar and array inputs
    if jnp.isscalar(a) or a.ndim == 0:
        return jax.grad(energydensity_for_diff)(a)
    else:
        # For array inputs, use vmap to vectorize the gradient
        grad_fn = jax.vmap(jax.grad(energydensity_for_diff))
        return grad_fn(a)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def E_a(
    a: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Dimensionless Hubble parameter E(a) = H(a)/H0.

    The normalized Hubble parameter is given by:

    $$E(a) = \\sqrt{\\Omega_{\\gamma,0} a^{-4} + \\Omega_{\\mathrm{cb},0} a^{-3} + \\Omega_{\\Lambda,0} \\rho_{\\mathrm{DE}}(a) + \\Omega_{\\nu}(a) + \\Omega_{k,0} a^{-2}}$$

    where:

    - $\\Omega_{\\gamma,0}$ is the photon density parameter today
    - $\\Omega_{\\mathrm{cb},0}$ is the cold dark matter + baryon density parameter today
    - $\\Omega_{\\Lambda,0}$ is the dark energy density parameter today (from flatness constraint)
    - $\\rho_{\\mathrm{DE}}(a)$ is the normalized dark energy density
    - $\\Omega_{\\nu}(a)$ is the massive neutrino contribution
    - $\\Omega_{k,0}$ is the curvature density parameter today

    Returns:
        Hubble parameter E(a). Handles NaN/Inf inputs by propagating them appropriately.
        Returns NaN for invalid parameter combinations.
    """
    # Convert inputs to arrays for consistent handling
    a_array = jnp.asarray(a)

    # Check for NaN inputs; a vector of species masses counts as one input
    mν_nan = jnp.any(jnp.isnan(jnp.asarray(mν)))
    # For arrays, handle element-wise
    if a_array.ndim > 0:
        nan_mask = _get_nan_mask(a, Ωcb0, h, mν_nan, w0, wa, Ωk0)
    else:
        # For scalars, check all inputs
        has_nan = _check_nan_inputs(a, Ωcb0, h, mν_nan, w0, wa, Ωk0)
        nan_mask = None

    # Physics constants
    Ωγ0 = 2.469e-5 / (h**2)  # Photon density parameter
    N_eff = 3.044  # Effective number of neutrino species

    # Calculate neutrino density at present day for universe constraint
    Ων0 = ΩνE2(1.0, Ωγ0, mν, N_eff, n_massless_ν)

    # Dark energy density parameter (closure constraint: Ωγ + Ωcb + Ων + ΩΛ + Ωk = 1)
    ΩΛ0 = 1.0 - (Ωγ0 + Ωcb0 + Ων0 + Ωk0)

    # Calculate individual density components at scale factor a

    # 1. Radiation (photons) component: Ωγ/a⁴
    Ωγ_a = Ωγ0 / jnp.power(a, 4.0)

    # 2. Matter (cold dark matter + baryons) component: Ωcb/a³
    Ωm_a = Ωcb0 / jnp.power(a, 3.0)

    # 3. Dark energy component: ΩΛ0 × ρDE(a)
    ρDE_a = rhoDE_a(a, w0, wa)
    ΩΛ_a = ΩΛ0 * ρDE_a

    # 4. Neutrino component: ΩνE2(a)
    Ων_a = ΩνE2(a, Ωγ0, mν, N_eff, n_massless_ν)

    # 5. Curvature component: Ωk/a²
    Ωk_a = Ωk0 / jnp.power(a, 2.0)

    # Total energy density: E²(a) = Ωγ(a) + Ωm(a) + ΩΛ(a) + Ων(a) + Ωk(a)
    E_squared = Ωγ_a + Ωm_a + ΩΛ_a + Ων_a + Ωk_a

    # Return Hubble parameter E(a) = √[E²(a)]
    result = jnp.sqrt(E_squared)

    # Handle a=0 (z=inf) case: E(0) = inf (radiation/matter dominate)
    result = jnp.where(a_array == 0.0, jnp.inf, result)

    # Propagate NaN appropriately
    if a_array.ndim > 0 and nan_mask is not None:
        # For arrays, apply element-wise NaN mask
        return jnp.where(nan_mask, jnp.nan, result)
    elif a_array.ndim == 0:
        # For scalars, use the has_nan flag
        return jnp.where(has_nan, jnp.nan, result)
    else:
        return result


@partial(jax.jit, static_argnames=("n_massless_ν",))
def E_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Dimensionless Hubble parameter E(z) = H(z)/H0.

    This is equivalent to E(a) with the transformation a = 1/(1+z).

    Returns:
        Hubble parameter E(z). Handles NaN/Inf inputs by propagating them appropriately.
    """
    # Convert redshift to scale factor
    a = a_z(z)

    # Return E(a) using existing function (which already has validation)
    return E_a(a, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def dlogEdloga(
    a: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Logarithmic derivative of the Hubble parameter.

    $$\\frac{\\mathrm{d} \\ln E}{\\mathrm{d} \\ln a} = \\frac{a}{E} \\frac{\\mathrm{d}E}{\\mathrm{d}a}$$

    This quantity appears in the growth factor differential equation.

    Returns:
        Logarithmic derivative d(ln E)/d(ln a).
    """

    # Physics constants
    Ωγ0 = 2.469e-5 / (h**2)  # Photon density parameter
    N_eff = 3.044  # Effective number of neutrino species

    # Calculate neutrino density at present day for universe constraint
    Ων0 = ΩνE2(1.0, Ωγ0, mν, N_eff, n_massless_ν)

    # Dark energy density parameter (closure constraint: Ωγ + Ωcb + Ων + ΩΛ + Ωk = 1)
    ΩΛ0 = 1.0 - (Ωγ0 + Ωcb0 + Ων0 + Ωk0)

    # Get E(a) for normalization
    E_a_val = E_a(a, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Compute derivatives of density components
    # d/da(Ωγ0/a⁴) = -4*Ωγ0/a⁵
    dΩγ_da = -4.0 * Ωγ0 / jnp.power(a, 5.0)

    # d/da(Ωcb0/a³) = -3*Ωcb0/a⁴
    dΩm_da = -3.0 * Ωcb0 / jnp.power(a, 4.0)

    # d/da(ΩΛ0*ρDE(a)) = ΩΛ0 * dρDE/da
    dΩΛ_da = ΩΛ0 * drhoDE_da(a, w0, wa)

    # d/da(ΩνE2(a))
    dΩν_da = dΩνE2da(a, Ωγ0, mν, N_eff, n_massless_ν)

    # d/da(Ωk0/a²) = -2*Ωk0/a³
    dΩk_da = -2.0 * Ωk0 / jnp.power(a, 3.0)

    # Total derivative dE²/da
    dE2_da = dΩγ_da + dΩm_da + dΩΛ_da + dΩν_da + dΩk_da

    # dE/da = (1/2E) * dE²/da
    dE_da = 0.5 / E_a_val * dE2_da

    # d(log E)/d(log a) = (a/E) * dE/da
    return (a / E_a_val) * dE_da


@partial(jax.jit, static_argnames=("n_massless_ν",))
def Ωm_a(
    a: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Matter density parameter Ωₘ(a) at scale factor a.

    $$\\Omega_{\\mathrm{m}}(a) = \\frac{\\Omega_{\\mathrm{cb},0} a^{-3}}{E(a)^2}$$

    where E(a) is the normalized Hubble parameter.

    Returns:
        Matter density parameter Ωₘ(a).
    """
    # Get E(a)
    E_a_val = E_a(a, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Formula: Ωm(a) = Ωcb0 × a^(-3) / E(a)²
    return Ωcb0 * jnp.power(a, -3.0) / jnp.power(E_a_val, 2.0)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def Ωm_a_total(
    a: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Total matter density parameter Ωₘ(a) = Ω_cb(a) + Ω_ν,massive(a) at scale factor a.

    $$\\Omega_{\\mathrm{m}}(a) = \\frac{\\Omega_{\\mathrm{cb},0} a^{-3}
    + \\left[\\Omega_{\\nu}(a; m_\\nu) - \\Omega_{\\nu}(a; 0)\\right] E(a)^2}{E(a)^2}$$

    Unlike :func:`Ωm_a` (cold dark matter + baryons only), this adds the
    actual mass-induced neutrino energy density, using the same
    Fermi-Dirac-integral-based :func:`ΩνE2` as :func:`E_a`/:func:`dlogEdloga`.

    Note the subtraction of $\\Omega_{\\nu}(a; 0)$: with $N_{\\mathrm{eff}}$
    massless neutrinos, :func:`ΩνE2` does *not* vanish at $m_\\nu = 0$ — it
    returns the (nonzero) purely relativistic neutrino radiation density,
    set by the neutrino temperature ($T_\\nu = 0.71611\\,T_{\\mathrm{CMB}}$)
    exactly like the photon term $\\Omega_{\\gamma,0} a^{-4}$. This floor is
    its own explicit, separate $\\propto a^{-4}$ term summed directly into
    $E(a)^2$ in :func:`E_a` (the flatness closure only uses it once, to solve
    for the constant $\\Omega_{\\Lambda,0}$; it is not otherwise routed through
    dark energy) — it is radiation, not matter, at every epoch. Subtracting
    the massless baseline isolates the density genuinely attributable to
    nonzero neutrino mass: it is identically zero whenever $m_\\nu = 0$ (so
    ``species="m"`` degenerates exactly to ``species="cb"``, as it must
    physically), and grows from ~0 in the relativistic regime to the true
    non-relativistic $\\rho_\\nu(a) \\propto a^{-3}$ once $a$ drops below the
    non-relativistic transition $z_{\\mathrm{nr}} \\approx 110\\,(\\Sigma
    m_\\nu / 0.06\\,\\mathrm{eV})$.

    Returns:
        Total matter density parameter Ωₘ(a), including the mass-induced
        massive-neutrino contribution.
    """
    Ωγ0 = 2.469e-5 / (h**2)  # Photon density parameter
    N_eff = 3.044  # Effective number of neutrino species

    E_a_val = E_a(a, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)
    # Subtract the massless reference for every supplied species, not just one.
    Ων_massive_a = ΩνE2(a, Ωγ0, mν, N_eff, n_massless_ν) - ΩνE2(
        a, Ωγ0, jnp.zeros_like(jnp.asarray(mν)), N_eff, n_massless_ν
    )

    return (Ωcb0 * jnp.power(a, -3.0) + Ων_massive_a) / jnp.power(E_a_val, 2.0)


# Comoving distance r̃(z) = ∫ dz / E is evaluated in u = ln(1 + z), where the
# integrand dr̃/du = e^u / E is analytic and varies on scales of order one from
# the present day through matter-radiation equality and the neutrino
# transition. The mesh has _R_PANELS panels of width _R_WIDTH above u = 0 and
# _R_NEG_PANELS below it, so it covers -0.9 < z < 2.7e5. A redshift outside
# returns the distance at the nearest end of the mesh (the neglected tail
# beyond z = 2.7e5 is 1.5e-4 of r̃, and polynomial extrapolation diverges).
#
# On each panel the integrand is sampled at _R_NODES Gauss-Legendre nodes.
# Their weighted sum gives the panel integral, the cumulative sum the distance
# at every panel edge, and the samples define the degree-(_R_NODES - 1)
# interpolating polynomial. A requested z is reached from the nearest edge
# between it and u = 0 by integrating that polynomial, exactly, with
# _R_NODES // 2 Gauss-Legendre nodes. E is therefore evaluated
# _R_NODES * (_R_PANELS + _R_NEG_PANELS) times per call, however many z are
# requested.
#
# Against quadax.quadgk (rtol 1e-13) over 247 cosmologies (the corners and 200
# random points of 0.020 <= ω_b <= 0.025, 0.08 <= ω_cdm <= 0.16,
# 55 <= H0 <= 79, 0.01 <= mν <= 0.5, -3 <= w0 <= 0.5, -3 <= wa <= 2 with
# w0 + wa < -0.5, -0.1 <= Ωk <= 0.1) at 0 < z <= 2.5e5, the worst relative
# error of r̃ is (nodes x panels, width 12.5 / panels):
#   12 x 50  1.6e-8    12 x 100  1.8e-12    16 x 50  2.1e-11
#   16 x 63  4.8e-13   16 x 80   8.5e-15    16 x 100 1.2e-15
#   20 x 50  5.4e-14   20 x 80   1.5e-15
# 16 x 80 is at rounding level. The derivatives with respect to Ωcb0, h, mν,
# w0, wa and Ωk0 (forward mode), against a 20 x 200 mesh that agrees with
# finite differences of the quadgk reference to 2e-10, differ by at most 4e-15
# of the largest derivative over z, and by 5e-13 relative wherever a
# derivative exceeds 1e-3 of its largest value.
_R_NODES = 16
_R_PANELS = 80
_R_NEG_PANELS = 15
_R_WIDTH = 12.5 / _R_PANELS


def _legendre_terms(t, n):
    """Legendre polynomials P_0(t), ..., P_{n-1}(t) as a list of arrays."""
    terms = [jnp.ones_like(t), t]
    for k in range(2, n):
        terms.append(((2 * k - 1) * t * terms[-1] - (k - 1) * terms[-2]) / k)
    return terms[:n]


_R_X, _R_W = gauss_legendre(_R_NODES)
_R_XP, _R_WP = gauss_legendre(_R_NODES // 2)
# Legendre coefficients of the interpolating polynomial: c = _R_PROJECT @ samples
# (discrete orthogonality of the Legendre polynomials on the Gauss nodes).
_R_PROJECT = (
    (2.0 * jnp.arange(_R_NODES) + 1.0)[:, None]
    / 2.0
    * jnp.stack(_legendre_terms(_R_X, _R_NODES))
    * _R_W
)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def r̃_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Dimensionless comoving distance r̃(z).

    The conformal distance is given by:

    $$\\tilde{r}(z) = \\int_0^z \\frac{\\mathrm{d}z'}{E(z')}$$

    where E(z) is the normalized Hubble parameter.

    E is evaluated once on a fixed mesh in ln(1 + z) (see :data:`_R_NODES`) and
    every requested z is reached from the mesh by integrating a local
    polynomial; the relative error is below 1e-13 for -0.5 <= z < 2.7e5 (it
    grows towards z = -0.9 only where E^2 approaches zero in the future), and a
    z outside -0.9 < z < 2.7e5 returns the distance at the nearest end.

    Returns:
        Conformal distance. Propagates NaN values and handles invalid parameters gracefully.
    """
    has_nan = _check_nan_inputs(z, Ωcb0, h, mν, w0, wa, Ωk0)

    z = jnp.asarray(z)
    u = jnp.log1p(z).ravel()
    u = jnp.clip(u, -_R_NEG_PANELS * _R_WIDTH, _R_PANELS * _R_WIDTH)
    params = (Ωcb0, h, mν, w0, wa, Ωk0, n_massless_ν)
    n_neg = _R_NEG_PANELS

    def sample(first_panel, n_panels):
        """Integrand dr̃/du at the Gauss nodes of consecutive panels."""
        edges = (first_panel + jnp.arange(n_panels)) * _R_WIDTH
        ũ = edges[:, None] + 0.5 * _R_WIDTH * (_R_X + 1.0)
        # E_a takes one scale factor when mν is a vector of species masses.
        E = jax.vmap(lambda ũ_i: E_a(jnp.exp(-ũ_i), *params))(ũ.ravel())
        return jnp.exp(ũ) / E.reshape(ũ.shape)

    # The future side of the mesh can have E^2 < 0 for a valid past, so it is
    # only evaluated when some z < 0 is requested.
    samples_neg = jax.lax.cond(
        jnp.any(u < 0.0),
        lambda: sample(-n_neg, n_neg),
        lambda: jnp.zeros((n_neg, _R_NODES)),
    )
    samples = jnp.concatenate([samples_neg, sample(0, _R_PANELS)])
    coeffs = samples @ _R_PROJECT.T
    panel_integrals = 0.5 * _R_WIDTH * (samples @ _R_W)
    # Distance at the panel edges -n_neg ... _R_PANELS, zero at edge 0.
    cumulative = jnp.concatenate(
        [
            -jnp.cumsum(panel_integrals[:n_neg][::-1])[::-1],
            jnp.zeros(1),
            jnp.cumsum(panel_integrals[n_neg:]),
        ]
    )

    # Anchor: the panel edge between u and 0 (nearest to u). The panel
    # holding the segment from the anchor to u supplies the polynomial.
    edge = jnp.where(u >= 0.0, jnp.floor(u / _R_WIDTH), jnp.ceil(u / _R_WIDTH))
    edge = jnp.clip(edge.astype(int), -n_neg, _R_PANELS)
    panel = jnp.clip(jnp.where(u >= 0.0, edge, edge - 1), -n_neg, _R_PANELS - 1)
    anchor = edge * _R_WIDTH
    length = u - anchor
    ũ = anchor[:, None] + 0.5 * length[:, None] * (_R_XP + 1.0)
    t = 2.0 * (ũ - (panel * _R_WIDTH)[:, None]) / _R_WIDTH - 1.0
    c = coeffs[panel + n_neg]
    polynomial = sum(
        c[:, k, None] * P for k, P in enumerate(_legendre_terms(t, _R_NODES))
    )
    result = cumulative[edge + n_neg] + 0.5 * length * (polynomial @ _R_WP)

    result = result.reshape(z.shape)
    return jnp.where(has_nan, jnp.full_like(result, jnp.nan), result)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def d̃M_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Dimensionless transverse comoving distance d̃M(z).

    This is the transverse comoving distance without the c/(H0) factor.
    Accounts for spatial curvature via the S_of_K function.

    Parameters:
        z: Redshift (scalar or array)
        Ωcb0: Present-day CDM+baryon density parameter
        h: Dimensionless Hubble parameter (H0 = 100h km/s/Mpc)
        mν: Neutrino mass in eV
        w0: Dark energy equation of state parameter
        wa: Dark energy equation of state derivative
        Ωk0: Curvature density parameter

    Returns:
        Dimensionless transverse comoving distance
    """
    # Get dimensionless comoving distance
    r̃ = r̃_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Apply curvature correction
    return S_of_K(Ωk0, r̃)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def d̃A_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Dimensionless angular diameter distance d̃A(z).

    This is the angular diameter distance without the c/(H0) factor:
    d̃A(z) = d̃M(z) / (1+z)

    Parameters:
        z: Redshift (scalar or array)
        Ωcb0: Present-day CDM+baryon density parameter
        h: Dimensionless Hubble parameter (H0 = 100h km/s/Mpc)
        mν: Neutrino mass in eV
        w0: Dark energy equation of state parameter
        wa: Dark energy equation of state derivative
        Ωk0: Curvature density parameter

    Returns:
        Dimensionless angular diameter distance
    """
    # Get dimensionless transverse comoving distance
    d̃M = d̃M_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Apply (1+z) factor for angular diameter distance
    return d̃M / (1.0 + z)


@jax.custom_jvp
def S_of_K(
    Ω: Union[float, jnp.ndarray], r: Union[float, jnp.ndarray]
) -> Union[float, jnp.ndarray]:
    """
    Transverse comoving distance with curvature correction.

    This function handles three cases:
    - Ω == 0 (flat): S(r) = r
    - Ω > 0 (closed): S(r) = sinh(√Ω r) / √Ω
    - Ω < 0 (open): S(r) = sin(√|Ω| r) / √|Ω|

    Args:
        Ω: Curvature parameter (Ωk0)
        r: Comoving distance

    Returns:
        Transverse comoving distance
    """
    # Use jnp.where for JAX compatibility, but avoid forming inactive 0/0
    # branches at Ω = 0.  Reverse-mode AD transposes through both operands of
    # jnp.where, so dormant sinh(0)/0 or sin(0)/0 branches can poison gradients
    # even when the primal value is selected from the flat branch.
    flat_result = r

    # Handle Ω > 0 case (closed, hyperbolic)
    a = jnp.sqrt(jnp.abs(Ω))
    a_safe = jnp.where(a > 0.0, a, 1.0)
    closed_result = jnp.sinh(a_safe * r) / a_safe

    # Handle Ω < 0 case (open, trigonometric)
    open_result = jnp.sin(a_safe * r) / a_safe

    # Select appropriate result based on Ω value
    # Use nested jnp.where for the three-way branch
    result = jnp.where(
        Ω == 0.0, flat_result, jnp.where(Ω > 0.0, closed_result, open_result)
    )

    return result


@S_of_K.defjvp
def S_of_K_jvp(primals, tangents):
    """
    Custom JVP (forward-mode derivative) for S_of_K.

    This provides analytical derivatives at Ω=0, matching the Julia rrule behavior:
    - dS/dΩ at Ω=0 = r³/6 (analytical limit as Ω→0)
    - dS/dr at Ω=0 = 1

    For Ω ≠ 0, uses the analytical branch derivatives.
    """
    Ω, r = primals
    dΩ, dr = tangents

    # Compute primal value
    y = S_of_K(Ω, r)

    # Compute derivatives
    # For Ω > 0 (closed/hyperbolic):
    #   S = sinh(√Ω r) / √Ω
    #   dS/dΩ = r/(2Ω) [cosh(√Ω r) - sinh(√Ω r)/(√Ω r)]
    #   dS/dr = cosh(√Ω r)

    # For Ω < 0 (open/trigonometric):
    #   S = sin(√|Ω| r) / √|Ω|
    #   dS/dΩ = r/(2|Ω|) [sin(√|Ω| r)/(√|Ω| r) - cos(√|Ω| r)]
    #   dS/dr = cos(√|Ω| r)

    # For Ω = 0 (flat):
    #   S = r
    #   dS/dΩ = r³/6 (analytical limit)
    #   dS/dr = 1

    # Derivative w.r.t. r
    a = jnp.sqrt(jnp.abs(Ω))
    dS_dr_closed = jnp.cosh(a * r)
    dS_dr_open = jnp.cos(a * r)
    dS_dr_flat = 1.0

    dS_dr = jnp.where(
        Ω == 0.0, dS_dr_flat, jnp.where(Ω > 0.0, dS_dr_closed, dS_dr_open)
    )

    # Derivative w.r.t. Ω
    # For Ω > 0: dS/dΩ = r/(2Ω) * [cosh(√Ω r) - sinh(√Ω r)/(√Ω r)]
    ar = a * r
    # Safe division: avoid division by zero when Ω is near zero
    Ω_safe = jnp.where(jnp.abs(Ω) > 1e-15, Ω, 1.0)  # Use 1.0 as dummy value
    ar_safe = jnp.where(jnp.abs(ar) > 1e-15, ar, 1.0)

    dS_dΩ_closed = r / (2.0 * Ω_safe) * (jnp.cosh(ar) - jnp.sinh(ar) / ar_safe)

    # For Ω < 0: dS/dΩ = r/(2|Ω|) * [sin(√|Ω| r)/(√|Ω| r) - cos(√|Ω| r)]
    # The sign is opposite to d/d|Ω| because |Ω| = -Ω in this branch.
    Ω_abs_safe = jnp.where(jnp.abs(Ω) > 1e-15, jnp.abs(Ω), 1.0)
    dS_dΩ_open = r / (2.0 * Ω_abs_safe) * (jnp.sin(ar) / ar_safe - jnp.cos(ar))

    # For Ω = 0: Analytical limit = r³/6
    dS_dΩ_flat = r**3 / 6.0

    dS_dΩ = jnp.where(
        Ω == 0.0, dS_dΩ_flat, jnp.where(Ω > 0.0, dS_dΩ_closed, dS_dΩ_open)
    )

    # Compute tangent
    y_dot = dS_dΩ * dΩ + dS_dr * dr

    return y, y_dot


@partial(jax.jit, static_argnames=("n_massless_ν",))
def r_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Line-of-sight comoving distance r(z) in Mpc.

    This is the conformal distance scaled to physical units.
    Independent of curvature (curvature only affects transverse distances).

    Returns:
        Line-of-sight comoving distance in Mpc
    """
    # Physical constants
    c_over_H0 = 2997.92458  # c/H₀ in Mpc when h=1 (speed of light / 100 km/s/Mpc)

    # Get conformal distance
    r_tilde = r̃_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Scale to physical units
    return c_over_H0 * r_tilde / h


@partial(jax.jit, static_argnames=("n_massless_ν",))
def dM_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Transverse comoving distance dM(z) in Mpc.

    For flat universe (Ωk=0): dM(z) = r(z) (comoving distance)
    For curved universe: dM(z) = c/H₀ × S(Ωk, r̃(z)) / h

    where S is the curvature correction function.

    Returns:
        Transverse comoving distance in Mpc
    """
    # Physical constants
    c_over_H0 = 2997.92458  # c/H₀ in Mpc when h=1 (speed of light / 100 km/s/Mpc)

    # Get conformal distance
    r_tilde = r̃_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Apply curvature correction
    # For flat universe (Ωk0 = 0), S_of_K returns r_tilde
    r_tilde_curved = S_of_K(Ωk0, r_tilde)

    # Scale to physical units
    return c_over_H0 * r_tilde_curved / h


@partial(jax.jit, static_argnames=("n_massless_ν",))
def dA_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Angular diameter distance dA(z) in Mpc.

    For curved universes, uses transverse comoving distance:
    dA(z) = dM(z) / (1+z)

    Returns:
        Angular diameter distance in Mpc
    """
    # Get transverse comoving distance
    dM = dM_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Apply (1+z) factor
    return dM / (1.0 + z)


_GROWTH_SOURCES = {"cb": Ωm_a, "m": Ωm_a_total}


def _growth_source(species):
    """Resolve the static model choice before constructing the ODE term."""
    try:
        return _GROWTH_SOURCES[species]
    except KeyError:
        raise ValueError(
            f"Unknown growth species prescription {species!r}; expected 'cb' or 'm'."
        ) from None


@partial(jax.jit, static_argnames=("source_fn", "n_massless_ν"))
def _growth_rhs(log_a, u, params, source_fn, n_massless_ν=0):
    """Numerical RHS specialized on a stable module-level source callable."""
    a = jnp.exp(log_a)
    D, dD_dloga = u
    dlogE_dloga = dlogEdloga(a, *params, n_massless_ν=n_massless_ν)
    Omega_source_a = source_fn(a, *params, n_massless_ν=n_massless_ν)
    du = jnp.array(
        [dD_dloga, -(2.0 + dlogE_dloga) * dD_dloga + 1.5 * Omega_source_a * D]
    )
    return du


@partial(jax.jit, static_argnames=("species", "n_massless_ν"))
def growth_ode_system(
    log_a, u, Ωcb0, h, mν=0.0, w0=-1.0, wa=0.0, Ωk0=0.0, species="cb", n_massless_ν=0
):
    """Compatibility entry point; the species string is resolved at trace time."""
    return _growth_rhs(
        log_a, u, (Ωcb0, h, mν, w0, wa, Ωk0), _growth_source(species), n_massless_ν
    )


# Integration range and initial conditions, following Effort.jl: start in deep
# matter domination, stop slightly past the present day.
_GROWTH_AMIN = 1.0 / 139.0
_GROWTH_LOG_A_MIN = jnp.log(_GROWTH_AMIN)
_GROWTH_LOG_A_MAX = jnp.log(1.01)
_GROWTH_U0 = jnp.array([_GROWTH_AMIN, _GROWTH_AMIN])  # [D, dD/d(log a)] at a_min

# Number of uniform log(a) steps of the fixed-step RK4 growth solve.
#
# The error is fourth order in the step for D, f and every parameter derivative
# alike. Against a 32000-step Tsit5 forward-mode reference, the worst relative
# error over six cosmologies (fiducial, mν = 0.3 eV, massless, Ωk0 = -0.1, and
# two with extreme w0/wa/Ωk0), both species and 0 <= z <= 100 is, for
# D / f / dD/dmν / dlnD/dmν / dlnD/dw0:
#   250 steps   6.7e-9 / 1.5e-8 / 1.7e-8 / 3.3e-8 / 1.1e-7
#   500 steps   4.3e-10 / 9.5e-10 / 1.0e-9 / 2.3e-9 / 6.7e-9
#  1000 steps   2.7e-11 / 5.9e-11 / 6.2e-11 / 1.4e-10 / 4.2e-10
#  2000 steps   1.7e-12 / 3.7e-12 / 3.8e-12 / 9.0e-12 / 2.6e-11
# 1000 steps keeps every derivative column below 5e-10; the cost is linear in
# the step count.
_GROWTH_STEPS = 1000


def _growth_coefficients(log_a, params, source_fn):
    """
    Matrices A(log a) of the linear growth system y' = A y, y = [D, dD/dlog a].

    The background is evaluated once over the whole array ``log_a``.

    Returns:
        Array of shape ``(*log_a.shape, 2, 2)``.
    """
    a = jnp.exp(log_a)
    b = 2.0 + dlogEdloga(a, *params)
    c = 1.5 * source_fn(a, *params)
    zero = jnp.zeros_like(a)
    return jnp.stack(
        [jnp.stack([zero, jnp.ones_like(a)], -1), jnp.stack([c, -b], -1)], -2
    )


def _rk4_matrix(A0, Am, A1, dt):
    """
    Matrix M with y(t + dt) = M y(t) for one RK4 step of y' = A(t) y.

    ``A0``, ``Am``, ``A1`` are A at t, t + dt/2 and t + dt; ``dt`` is
    broadcast against their leading axes.
    """
    I = jnp.eye(2)
    dt = dt[..., None, None]
    K1 = A0
    K2 = Am @ (I + 0.5 * dt * K1)
    K3 = Am @ (I + 0.5 * dt * K2)
    K4 = A1 @ (I + dt * K3)
    return I + dt / 6.0 * (K1 + 2.0 * K2 + 2.0 * K3 + K4)


def _growth_solve(log_a_eval, params, species):
    """
    Growth ODE solution [D, dD/dlog a] at ``log_a_eval``.

    The system is linear, y' = A(log a) y, so one RK4 step is a 2x2 matrix
    M_n. The step matrices of the whole mesh are built in one vectorised pass
    and their cumulative products y_n = M_n ... M_1 y_0 are taken with a
    log-depth associative scan. Each requested point is reached by one RK4
    step of length ``log_a - log_a_n`` from the mesh node n at or below it.
    ``log_a_eval`` must lie within the integration range.

    Returns:
        Array of shape ``(len(log_a_eval), 2)`` holding [D, dD/dlog a].
    """
    source_fn = _growth_source(species)
    n = _GROWTH_STEPS
    h = (_GROWTH_LOG_A_MAX - _GROWTH_LOG_A_MIN) / n

    # Mesh nodes and step midpoints, interleaved: node k sits at index 2k.
    nodes = _GROWTH_LOG_A_MIN + 0.5 * h * jnp.arange(2 * n + 1)
    A = _growth_coefficients(nodes, params, source_fn)
    M = _rk4_matrix(A[0:-1:2], A[1::2], A[2::2], jnp.full(n, h))
    steps = jax.lax.associative_scan(lambda first, second: second @ first, M)
    states = jnp.concatenate([_GROWTH_U0[None], steps @ _GROWTH_U0], axis=0)

    k = jnp.clip(jnp.floor((log_a_eval - _GROWTH_LOG_A_MIN) / h).astype(int), 0, n - 1)
    dt = log_a_eval - (_GROWTH_LOG_A_MIN + k * h)
    A_mid, A_end = jnp.split(
        _growth_coefficients(
            jnp.concatenate([log_a_eval - 0.5 * dt, log_a_eval]), params, source_fn
        ),
        2,
    )
    M = _rk4_matrix(A[2 * k], A_mid, A_end, dt)
    return jnp.einsum("pij,pj->pi", M, states[k])


def growth_solver(
    a_span, Ωcb0, h, mν=0.0, w0=-1.0, wa=0.0, Ωk0=0.0, return_both=False, species="cb",
    n_massless_ν=0,
):
    """
    Solve the growth factor ODE.

    The linear growth factor D(a) satisfies the differential equation:

    $$\\frac{\\mathrm{d}^2 D}{\\mathrm{d}(\\ln a)^2} + \\left(2 + \\frac{\\mathrm{d} \\ln E}{\\mathrm{d} \\ln a}\\right) \\frac{\\mathrm{d} D}{\\mathrm{d} \\ln a} - \\frac{3}{2} \\Omega_{\\mathrm{source}}(a) D = 0$$

    with initial conditions D(a_i) = a_i and $\\mathrm{d}D/\\mathrm{d}(\\ln a)|_{a_i} = 1$ for matter domination.

    The initial conditions set the amplitude normalization. The solution is
    not subsequently rescaled to unity at the present day; this convention
    matches Effort.jl and the power-spectrum artifacts that consume it.

    ``species`` selects the source term $\\Omega_{\\mathrm{source}}(a)$:

    - ``"cb"`` (default): $\\Omega_{\\mathrm{source}}(a) = \\Omega_{\\mathrm{cb}}(a)$
      (:func:`Ωm_a`), the cold dark matter + baryon density only. This is the
      Effort.jl convention and is the correct source for the growth of the
      cold+baryon field, e.g. for galaxy redshift-space distortions where
      only cb clusters on small scales.
    - ``"m"``: adds the mass-induced background density
      ``rho_nu(masses) - rho_nu(zeros_like(masses))`` (:func:`Ωm_a_total`).
      This is a scale-independent source approximation, not a Boltzmann
      prediction of total-matter growth. It is not ``rho_nu - 3*p_nu`` and
      does not model scale-dependent neutrino clustering or free-streaming.

    Strictly, neither prescription is exact once neutrinos free-stream:
    a free-streaming species does not obey the same second-order growth
    equation as a pressureless fluid, so both source terms carry residuals
    of order $f_\\nu = \\Omega_\\nu / \\Omega_m$ relative to a full multi-fluid
    (e.g. Boltzmann-code) growth calculation.

    The ODE is integrated with a fixed-step RK4 scheme on a uniform log(a) mesh
    (:data:`_GROWTH_STEPS`), written as a cumulative product of 2x2 step
    matrices so that it is differentiable by plain autodiff in both modes.

    Returns:
        Growth factor D(a) or tuple (D, dD/dloga) if return_both=True.
        Returns NaN for invalid inputs instead of crashing.
    """

    # Parameter validation for non-JIT context
    try:
        # Try scalar validation - will fail in JIT context
        if float(Ωcb0) <= 0:
            raise ValueError("Matter density Ωcb0 must be positive")
        if float(h) <= 0:
            raise ValueError("Hubble parameter h must be positive")
    except (TypeError, jax.errors.TracerBoolConversionError):
        # In JIT context, skip validation and rely on clamping
        pass

    # Parameter clamping for numerical stability in JIT context
    Ωcb0 = jnp.maximum(Ωcb0, 1e-6)  # Ensure positive matter density
    h = jnp.maximum(h, 1e-6)  # Ensure positive Hubble parameter

    log_a_min = _GROWTH_LOG_A_MIN
    log_a_max = _GROWTH_LOG_A_MAX

    # Integration arguments
    args = (Ωcb0, h, mν, w0, wa, Ωk0, n_massless_ν)

    # No normalization - return raw ODE solution to match Effort.jl
    # (Effort.jl does not normalize D(z) to D(z=0) = 1)

    # Evaluate at requested scale factors without normalization
    a_span = jnp.asarray(a_span)
    log_a_span = jnp.log(a_span)

    # One solve serves every evaluation point: the two range endpoints used by
    # the extrapolation branches, followed by the requested points. Points
    # outside the integration range take those branches, so the solution is
    # sampled at their clamped positions, which keeps their tangents finite.
    sampled = _growth_solve(
        jnp.concatenate(
            [
                jnp.stack([log_a_min, log_a_max]),
                jnp.atleast_1d(jnp.clip(log_a_span, log_a_min, log_a_max)),
            ]
        ),
        args,
        species,
    )
    sol_min = sampled[0]
    sol_max = sampled[1]
    sol_span = sampled[2:]

    # Handle both scalar and array inputs
    if jnp.isscalar(a_span) or a_span.ndim == 0:
        sol_normal = sol_span[0]

        # Early times: D ∝ a in matter domination
        early_D = a_span / jnp.exp(log_a_min) * sol_min[0]
        early_dD = sol_min[1]

        # Late times: use latest solution value
        late_D = sol_max[0]
        late_dD = sol_max[1]

        # Normal range: use interpolated solution
        normal_D = sol_normal[0]
        normal_dD = sol_normal[1]

        # Use JAX conditional to select result
        D_result = jax.lax.cond(
            log_a_span < log_a_min,
            lambda: early_D,
            lambda: jax.lax.cond(
                log_a_span > log_a_max, lambda: late_D, lambda: normal_D
            ),
        )

        if return_both:
            dD_dloga_result = jax.lax.cond(
                log_a_span < log_a_min,
                lambda: early_dD,
                lambda: jax.lax.cond(
                    log_a_span > log_a_max, lambda: late_dD, lambda: normal_dD
                ),
            )

        # Handle potential numerical issues
        D_result = jnp.where(jnp.isfinite(D_result), D_result, 0.0)
        if return_both:
            dD_dloga_result = jnp.where(
                jnp.isfinite(dD_dloga_result), dD_dloga_result, 0.0
            )
            return (D_result, dD_dloga_result)
        else:
            return D_result
    else:

        def evaluate_single(log_a_val, sol_normal):
            # For values outside integration range, extrapolate
            early_condition = log_a_val < log_a_min
            late_condition = log_a_val > log_a_max

            # Early times: D ∝ a in matter domination
            early_D = jnp.exp(log_a_val) / jnp.exp(log_a_min) * sol_min[0]
            early_dD = sol_min[1]

            # Late times: use latest solution value
            late_D = sol_max[0]
            late_dD = sol_max[1]

            # Normal range: interpolate from solution
            normal_D = sol_normal[0]
            normal_dD = sol_normal[1]

            # Choose result based on conditions
            D_result = jnp.where(
                early_condition, early_D, jnp.where(late_condition, late_D, normal_D)
            )

            if return_both:
                dD_result = jnp.where(
                    early_condition,
                    early_dD,
                    jnp.where(late_condition, late_dD, normal_dD),
                )
                return (D_result, dD_result)
            else:
                return D_result

        if return_both:
            results = jax.vmap(evaluate_single)(log_a_span, sol_span)
            D_array = results[0]
            dD_array = results[1]
            # Handle potential numerical issues
            D_array = jnp.where(jnp.isfinite(D_array), D_array, 0.0)
            dD_array = jnp.where(jnp.isfinite(dD_array), dD_array, 0.0)
            return (D_array, dD_array)
        else:
            result = jax.vmap(evaluate_single)(log_a_span, sol_span)
            # Handle potential numerical issues
            result = jnp.where(jnp.isfinite(result), result, 0.0)
            return result


@partial(jax.jit, static_argnames=("species", "n_massless_ν"))
def D_z(
    z, Ωcb0, h, mν=0.0, w0=-1.0, wa=0.0, Ωk0=0.0, species="cb", n_massless_ν=0
) -> Union[float, jnp.ndarray]:
    """
    Linear growth factor D(z).

    The growth factor uses the early-time normalization set by
    :func:`growth_solver`, namely D(a_i) = a_i in matter domination. It is not
    rescaled to D(z=0) = 1.

    ``species`` selects the growth-equation source term, see
    :func:`growth_solver`: ``"cb"`` (default) sources growth with the cold +
    baryon density only (the smooth-neutrino approximation);
    ``"m"`` adds the mass-induced neutrino source approximation. Neither
    is a full scale-dependent growth prediction. The default reproduces the exact
    pre-existing behaviour of this function.

    Returns:
        jnp.ndarray: Linear growth factor D(z). Returns NaN for NaN inputs,
            handles invalid parameters gracefully.
    """
    # Check for NaN inputs (JAX-compatible)
    has_nan = _check_nan_inputs(z, Ωcb0, h, mν, w0, wa, Ωk0)

    # If any input is NaN, return NaN immediately
    # Use lax.cond to handle this in a JIT-compatible way
    def compute_growth():
        # Convert redshift to scale factor
        z_array = jnp.asarray(z)
        z_eval = jnp.where(jnp.isnan(z_array), 0.0, z_array)
        a = a_z(z_eval)

        # Handle both scalar and array inputs
        if jnp.isscalar(z) or z_array.ndim == 0:
            a_span = jnp.array([a])
            D_result = growth_solver(
                a_span, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, species=species,
                n_massless_ν=n_massless_ν,
            )
            return D_result[0]
        else:
            # For array inputs, solve once and interpolate.  Evaluate NaN
            # redshifts at a harmless placeholder and restore their mask below.
            a_array = a
            return growth_solver(
                a_array, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, species=species,
                n_massless_ν=n_massless_ν,
            )

    def return_nan():
        # Return NaN with appropriate shape
        if jnp.isscalar(z) or jnp.asarray(z).ndim == 0:
            return jnp.nan
        else:
            return jnp.full_like(jnp.asarray(z), jnp.nan)

    # Use conditional to avoid running solver with scalar NaN parameters.  For
    # array-valued redshifts, _check_nan_inputs intentionally leaves the mask to
    # the caller so one bad element does not force every output to NaN; the
    # compute branch evaluates those entries at a safe placeholder and restores
    # the original NaN mask here.
    result = jax.lax.cond(has_nan, return_nan, compute_growth)
    z_nan_mask = jnp.isnan(jnp.asarray(z))
    return jnp.where(z_nan_mask, jnp.full_like(result, jnp.nan), result)


@partial(jax.jit, static_argnames=("species", "n_massless_ν"))
def f_z(
    z, Ωcb0, h, mν=0.0, w0=-1.0, wa=0.0, Ωk0=0.0, species="cb", n_massless_ν=0
) -> Union[float, jnp.ndarray]:
    """
    Growth rate f(z) = d log D / d log a.

    The growth rate is defined as:

    $$f(z) = \\frac{\\mathrm{d} \\ln D}{\\mathrm{d} \\ln a}$$

    where D is the linear growth factor.

    ``species`` selects the growth-equation source term used to compute D,
    see :func:`growth_solver`: ``"cb"`` (default, reproduces the exact
    pre-existing behaviour of this function) or ``"m"``.

    Returns:
        jnp.ndarray: Growth rate f(z). Returns NaN for NaN inputs, handles
            invalid parameters gracefully.
    """
    # Check for NaN inputs (JAX-compatible)
    has_nan = _check_nan_inputs(z, Ωcb0, h, mν, w0, wa, Ωk0)

    # Handle both scalar and array inputs
    z_array = jnp.asarray(z)
    z_eval = jnp.where(jnp.isnan(z_array), 0.0, z_array)
    a_array = jnp.asarray(a_z(z_eval))

    if z_array.ndim == 0:
        # Scalar case - get both D and dD/dloga from growth solver
        D, dD_dloga = growth_solver(
            a_array,
            Ωcb0,
            h,
            mν=mν,
            w0=w0,
            wa=wa,
            Ωk0=Ωk0,
            return_both=True,
            species=species,
            n_massless_ν=n_massless_ν,
        )

        # Growth rate: f = (1/D) * dD/d(log a)
        f = dD_dloga / D

        # Propagate NaN if needed
        input_nan = has_nan | jnp.isnan(z_array)
        return jnp.where(input_nan, jnp.nan, f)
    else:
        # Array case - get both D and dD/dloga arrays from growth solver
        D_array, dD_dloga_array = growth_solver(
            a_array,
            Ωcb0,
            h,
            mν=mν,
            w0=w0,
            wa=wa,
            Ωk0=Ωk0,
            return_both=True,
            species=species,
            n_massless_ν=n_massless_ν,
        )

        # Growth rate: f = (1/D) * dD/d(log a) element-wise
        f_array = dD_dloga_array / D_array

        # Propagate NaN if needed.  Preserve element-wise NaNs in z while using
        # a safe placeholder for the ODE solution/evaluation above.
        input_nan = has_nan | jnp.isnan(z_array)
        return jnp.where(input_nan, jnp.full_like(f_array, jnp.nan), f_array)


@partial(jax.jit, static_argnames=("species", "n_massless_ν"))
def D_f_z(
    z, Ωcb0, h, mν=0.0, w0=-1.0, wa=0.0, Ωk0=0.0, species="cb", n_massless_ν=0
):
    """
    Linear growth factor and growth rate (D(z), f(z)).

    ``species`` selects the growth-equation source term, see
    :func:`growth_solver`: ``"cb"`` (default, reproduces the exact
    pre-existing behaviour of this function) or ``"m"``.
    """
    # Check scalar parameters and scalar redshift for NaN inputs.  Array-valued
    # redshifts are masked element-wise below.
    has_nan = _check_nan_inputs(z, Ωcb0, h, mν, w0, wa, Ωk0)

    # Handle both scalar and array inputs
    z_array = jnp.asarray(z)
    z_eval = jnp.where(jnp.isnan(z_array), 0.0, z_array)
    a_array = jnp.asarray(a_z(z_eval))

    if z_array.ndim == 0:
        # Scalar case - get both D and dD/dloga from growth solver
        D, dD_dloga = growth_solver(
            a_array,
            Ωcb0,
            h,
            mν=mν,
            w0=w0,
            wa=wa,
            Ωk0=Ωk0,
            return_both=True,
            species=species,
            n_massless_ν=n_massless_ν,
        )

        # Growth rate: f = (1/D) * dD/d(log a)
        f = dD_dloga / D

        input_nan = has_nan | jnp.isnan(z_array)
        return (
            jnp.where(input_nan, jnp.nan, D),
            jnp.where(input_nan, jnp.nan, f),
        )
    else:
        # Array case - get both D and dD/dloga arrays from growth solver
        D_array, dD_dloga_array = growth_solver(
            a_array,
            Ωcb0,
            h,
            mν=mν,
            w0=w0,
            wa=wa,
            Ωk0=Ωk0,
            return_both=True,
            species=species,
            n_massless_ν=n_massless_ν,
        )

        # Growth rate: f = (1/D) * dD/d(log a) element-wise
        f_array = dD_dloga_array / D_array

        input_nan = has_nan | jnp.isnan(z_array)
        return (
            jnp.where(input_nan, jnp.full_like(D_array, jnp.nan), D_array),
            jnp.where(input_nan, jnp.full_like(f_array, jnp.nan), f_array),
        )


@partial(jax.jit, static_argnames=("n_massless_ν",))
def ρc_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    # Critical density: ρc(z) = 3H²(z)/(8πG) = ρc0 × h² × E²(z)
    # where ρc0 = 2.7754×10¹¹ M☉/Mpc³ (in h=1 units)
    rho_c0_h2 = 2.7754e11  # M☉/Mpc³ in h² units
    E_z_val = E_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)
    return rho_c0_h2 * h**2 * E_z_val**2


@jax.jit
def Ωtot_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
) -> Union[float, jnp.ndarray]:
    # For flat universe: Ωtot = 1.0 exactly by construction
    # Return array of ones with same shape as input z
    z_array = jnp.asarray(z)
    return jnp.ones_like(z_array)


@partial(jax.jit, static_argnames=("n_massless_ν",))
def dL_z(
    z: Union[float, jnp.ndarray],
    Ωcb0: Union[float, jnp.ndarray],
    h: Union[float, jnp.ndarray],
    mν: Union[float, jnp.ndarray] = 0.0,
    w0: Union[float, jnp.ndarray] = -1.0,
    wa: Union[float, jnp.ndarray] = 0.0,
    Ωk0: Union[float, jnp.ndarray] = 0.0,
    n_massless_ν: int = 0,
) -> Union[float, jnp.ndarray]:
    """
    Luminosity distance at redshift z.

    For curved universes, uses transverse comoving distance:
    dL(z) = dM(z) * (1 + z)

    Args:
        z: Redshift
        Ωcb0: Present-day matter density parameter (CDM + baryons)
        h: Dimensionless Hubble parameter (H0 = 100h km/s/Mpc)
        mν: Sum of neutrino masses in eV
        w0: Dark energy equation of state parameter
        wa: Dark energy equation of state evolution parameter
        Ωk0: Curvature density parameter

    Returns:
        Luminosity distance in Mpc
    """
    # Get transverse comoving distance
    dM = dM_z(z, Ωcb0, h, mν=mν, w0=w0, wa=wa, Ωk0=Ωk0, n_massless_ν=n_massless_ν)

    # Apply (1+z) factor for luminosity distance
    return dM * (1.0 + z)
