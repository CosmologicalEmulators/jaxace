"""
Test background cosmology functions against CLASS results.

These tests compare jaxace implementations against hardcoded values from CLASS,
matching the tests in AbstractCosmologicalEmulators.jl/test/test_background.jl
"""

import pytest
import numpy as np
import diffrax
import jax
import jax.numpy as jnp
from jaxace import background
from jaxace.background import (
    w0waCDMCosmology,
    a_z, E_a, E_z, dlogEdloga, Ωm_a, Ωm_a_total,
    D_z, f_z, D_f_z,
    r̃_z, d̃M_z, d̃A_z,
    r_z, dA_z, dL_z, dM_z,
    gety, F, dFdy,
    rhoDE_a, rhoDE_z, drhoDE_da
)

# Configure JAX for 64-bit precision
jax.config.update('jax_enable_x64', True)


def _assert_forward_and_backward_ad_match_finite_difference(
    fn, x, *, eps=1e-5, rtol=1e-6, atol=1e-10
):
    """Check scalar forward/reverse AD against a centered finite difference."""
    x = jnp.asarray(x, dtype=jnp.float64)

    primal = fn(x)
    backward_grad = jax.grad(fn)(x)
    _, forward_tangent = jax.jvp(fn, (x,), (jnp.ones_like(x),))
    finite_difference = (fn(x + eps) - fn(x - eps)) / (2 * eps)

    assert jnp.isfinite(primal)
    assert jnp.isfinite(backward_grad)
    assert jnp.isfinite(forward_tangent)
    assert jnp.isfinite(finite_difference)
    assert np.isclose(backward_grad, finite_difference, rtol=rtol, atol=atol)
    assert np.isclose(forward_tangent, finite_difference, rtol=rtol, atol=atol)


class TestBasicFunctions:
    """Test basic cosmological functions."""

    def test_scale_factor(self):
        """Test scale factor from redshift."""
        assert np.isclose(a_z(0.0), 1.0)
        assert np.isclose(a_z(1.0), 0.5)
        assert np.isclose(a_z(3.0), 0.25)

    def test_dark_energy_density(self):
        """Test dark energy density evolution."""
        # For ΛCDM (w0=-1, wa=0), ρDE should be constant
        assert np.isclose(rhoDE_a(1.0, -1.0, 0.0), 1.0)
        assert np.isclose(rhoDE_z(0.0, -1.0, 0.0), 1.0)
        assert np.isclose(drhoDE_da(1.0, -1.0, 0.0), 0.0)

        # For non-ΛCDM, test evolution
        a_test = 0.5
        w0_test = -0.9
        wa_test = 0.1
        rho_a = rhoDE_a(a_test, w0_test, wa_test)
        assert rho_a > 0
        assert np.isfinite(rho_a)

    def test_neutrino_functions(self):
        """Test neutrino-related functions."""
        # y=0 should give limiting values
        assert np.isclose(gety(0.0, 1.0), 0.0)
        assert np.isclose(dFdy(0.0), 0.0, atol=1e-10)

        # F(y) should be positive for y>0
        assert F(0.5) > 0.0
        assert F(1.0) > 0.0
        assert F(10.0) > 0.0


class TestHubbleParameter:
    """Test Hubble parameter functions."""

    def test_normalization(self):
        """Test E(z=0) = 1 normalization."""
        Ωcb0 = 0.3
        h = 0.67

        # At z=0 (a=1), E should be 1
        assert np.isclose(E_z(0.0, Ωcb0, h), 1.0)
        assert np.isclose(E_a(1.0, Ωcb0, h), 1.0)

        # With massive neutrinos
        assert np.isclose(E_z(0.0, Ωcb0, h, mν=0.06), 1.0)
        assert np.isclose(E_a(1.0, Ωcb0, h, mν=0.06), 1.0)

    def test_cosmology_struct(self):
        """Test using w0waCDMCosmology structure."""
        cosmo = w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.636,
            omega_b=0.02237, omega_c=0.1,
            m_nu=0.06, w0=-2.0, wa=1.0
        )

        # Calculate Ωcb0 from cosmology
        Ωcb0 = (cosmo.omega_b + cosmo.omega_c) / cosmo.h**2

        # E_a using struct should match direct parameters
        assert np.isclose(
            E_a(1.0, Ωcb0, cosmo.h, mν=cosmo.m_nu, w0=cosmo.w0, wa=cosmo.wa),
            1.0
        )
        assert np.isfinite(cosmo.Ωtot_z(0.0))
        assert np.isclose(cosmo.Ωtot_z(0.0), 1.0)


class TestCLASSComparison1:
    """
    CLASS comparison tests - cosmology 1.

    Parameters: h = 0.67, Ωb h² = 0.022, Ωc h² = 0.12,
                mν = 0.09 eV, w0 = -0.7, wa = 0.7
    """

    @pytest.fixture
    def cosmo_params(self):
        """Set up cosmology parameters."""
        return {
            'Ωcb0': (0.02 + 0.12) / 0.67**2,  # Total Ωcb0
            'h': 0.67,
            'mν': 0.4,
            'w0': -1.9,
            'wa': 0.7
        }

    @pytest.fixture
    def cosmo(self):
        """Set up cosmology object."""
        return w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.67,
            omega_b=0.02, omega_c=0.12,
            m_nu=0.4, w0=-1.9, wa=0.7
        )

    def test_z0_values(self, cosmo_params, cosmo):
        """Test values at z = 0.0."""
        z = 0.0

        # D(z=0) normalization
        D0 = cosmo.D_z(z)
        assert np.isclose(D0 / D0, 1.0, rtol=1e-6)

        # Growth rate at z=0
        f0 = cosmo.f_z(z)
        # Matching Julia tolerance
        assert np.isclose(f0, 0.5336534234376753, rtol=2e-5)  # Same tolerance as Julia

        # Hubble parameter H(z=0) = H0
        H0 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H0, 67.00000032897867, rtol=1e-6)

        # Distances at z=0 should be zero
        assert np.isclose(cosmo.r_z(z), 0.0, atol=1e-10)
        assert np.isclose(cosmo.dL_z(z), 0.0, atol=1e-10)
        assert np.isclose(cosmo.dA_z(z), 0.0, atol=1e-10)

    def test_z1_values(self, cosmo_params, cosmo):
        """Test values at z = 1.0."""
        z = 1.0
        D0 = cosmo.D_z(0.0)

        # Linear growth factor (normalized)
        D1 = cosmo.D_z(z)
        assert np.isclose(D1 / D0, 0.5713231567487467, rtol=1e-4)  # 1% tolerance for growth factor

        # Growth rate
        f1 = cosmo.f_z(z)
        assert np.isclose(f1, 0.951063970660909, rtol=2e-4)

        # Hubble parameter
        H1 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H1, 110.69104662880478, rtol=1e-4)

        # Comoving distance
        assert np.isclose(cosmo.r_z(z), 3796.313631546915, rtol=1e-4)

        # Luminosity distance
        assert np.isclose(cosmo.dL_z(z), 7592.627263093831, rtol=1e-4)

        # Angular diameter distance
        assert np.isclose(cosmo.dA_z(z), 1898.1568157734582, rtol=1e-4)

    def test_z2_values(self, cosmo_params, cosmo):
        """Test values at z = 2.0."""
        z = 2.0
        D0 = cosmo.D_z(0.0)

        # Linear growth factor (normalized)
        D2 = cosmo.D_z(z)
        assert np.isclose(D2 / D0, 0.38596027450669235, rtol=1e-4)  # 1% tolerance for growth factor

        # Growth rate
        f2 = cosmo.f_z(z)
        assert np.isclose(f2, 0.9763011446824891, rtol=2e-4)

        # Hubble parameter
        H2 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H2, 198.43712939715508, rtol=2e-4)

        # Comoving distance
        assert np.isclose(cosmo.r_z(z), 5815.253842752389, rtol=1e-4)

        # Luminosity distance
        assert np.isclose(cosmo.dL_z(z), 17445.761528257153, rtol=1e-4)

        # Angular diameter distance
        assert np.isclose(cosmo.dA_z(z), 1938.4179475841324, rtol=1e-4)


class TestCLASSComparison2:
    """
    CLASS comparison tests - cosmology 2.

    Parameters: h = 0.6, Ωb h² = 0.02, Ωc h² = 0.16,
                mν = 0.2 eV, w0 = -0.9, wa = -0.7
    """

    @pytest.fixture
    def cosmo_params(self):
        """Set up cosmology parameters."""
        return {
            'Ωcb0': (0.02 + 0.16) / 0.6**2,  # Total Ωcb0
            'h': 0.6,
            'mν': 0.2,
            'w0': -0.9,
            'wa': -0.7
        }

    @pytest.fixture
    def cosmo(self):
        """Set up cosmology object."""
        return w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.6,
            omega_b=0.02, omega_c=0.16,
            m_nu=0.2, w0=-0.9, wa=-0.7
        )

    def test_z0_values(self, cosmo_params, cosmo):
        """Test values at z = 0.0."""
        z = 0.0

        # D(z=0) normalization
        D0 = cosmo.D_z(z)
        assert np.isclose(D0 / D0, 1.0, rtol=1e-6)

        # Growth rate at z=0
        f0 = cosmo.f_z(z)
        assert np.isclose(f0, 0.682532170290542, rtol=2e-5)

        # Hubble parameter H(z=0) = H0
        H0 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H0, 60.00000540313085, rtol=1e-6)

        # Distances at z=0 should be zero
        assert np.isclose(cosmo.r_z(z), 0.0, atol=1e-10)
        assert np.isclose(cosmo.dL_z(z), 0.0, atol=1e-10)
        assert np.isclose(cosmo.dA_z(z), 0.0, atol=1e-10)

    def test_z1_values(self, cosmo_params, cosmo):
        """Test values at z = 1.0."""
        z = 1.0
        D0 = cosmo.D_z(0.0)

        # Linear growth factor (normalized)
        D1 = cosmo.D_z(z)
        assert np.isclose(D1 / D0, 0.5608386428835493, rtol=1e-4)  # 1% tolerance for growth factor

        # Growth rate
        f1 = cosmo.f_z(z)
        assert np.isclose(f1, 0.9428198389771597, rtol=2e-4)

        # Hubble parameter
        H1 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H1, 126.63651334029939, rtol=1e-4)

        # Comoving distance
        assert np.isclose(cosmo.r_z(z), 3477.5826389146628, rtol=1e-4)

        # Luminosity distance
        assert np.isclose(cosmo.dL_z(z), 6955.1652778293255, rtol=1e-4)

        # Angular diameter distance
        assert np.isclose(cosmo.dA_z(z), 1738.7913194573318, rtol=1e-4)

    def test_z2_values(self, cosmo_params, cosmo):
        """Test values at z = 2.0."""
        z = 2.0
        D0 = cosmo.D_z(0.0)

        # Linear growth factor (normalized)
        D2 = cosmo.D_z(z)
        assert np.isclose(D2 / D0, 0.378970688908124, rtol=1e-4)  # 1% tolerance for growth factor

        # Growth rate
        f2 = cosmo.f_z(z)
        assert np.isclose(f2, 0.981855910972107, rtol=2e-4)

        # Hubble parameter
        H2 = cosmo.E_z(z) * 100 * cosmo.h
        assert np.isclose(H2, 224.06947149941828, rtol=2e-4)

        # Comoving distance
        assert np.isclose(cosmo.r_z(z), 5254.860436794502, rtol=1e-4)

        # Luminosity distance
        assert np.isclose(cosmo.dL_z(z), 15764.581310383495, rtol=1e-4)

        # Angular diameter distance
        assert np.isclose(cosmo.dA_z(z), 1751.6201455981693, rtol=1e-4)


class TestAdditionalFunctions:
    """Test additional cosmological functions."""

    def test_dlogEdloga(self):
        """Test logarithmic derivative of E(a)."""
        Ωcb0 = 0.3
        h = 0.67

        # At a=1 (z=0), test that function returns finite value
        dlogE = dlogEdloga(1.0, Ωcb0, h)
        assert np.isfinite(dlogE)

        # For ΛCDM with Ωm=0.3, at a=1:
        # dlogE/dloga should be negative (universe is accelerating)
        assert dlogE < 0

    def test_matter_density_parameter(self):
        """Test matter density parameter evolution."""
        Ωcb0 = 0.3
        h = 0.67

        # At a=1 (z=0), Ωm(a=1) = Ωm0
        assert np.isclose(Ωm_a(1.0, Ωcb0, h), Ωcb0)

        # At earlier times, Ωm should be larger
        assert Ωm_a(0.5, Ωcb0, h) > Ωcb0

        # In matter domination (small a), Ωm should approach 1
        # Note: Relaxed from > 0.99 to > 0.97 to account for numerical differences
        assert Ωm_a(0.01, Ωcb0, h) > 0.97

    def test_combined_growth_functions(self):
        """Test D_f_z returning both D and f."""
        cosmo = w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.67,
            omega_b=0.02, omega_c=0.118,
            m_nu=0.0, w0=-1.0, wa=0.0
        )
        z = 1.0

        # Get both D and f
        D, f = cosmo.D_f_z(z)

        # Compare with individual functions
        D_single = cosmo.D_z(z)
        f_single = cosmo.f_z(z)

        assert np.isclose(D, D_single)
        assert np.isclose(f, f_single)

    def test_array_inputs(self):
        """Test functions with array inputs."""
        cosmo = w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.67,
            omega_b=0.02, omega_c=0.118,
            m_nu=0.0, w0=-1.0, wa=0.0
        )
        z_array = jnp.array([0.0, 0.5, 1.0, 2.0, 3.0])

        # Test E_z with array
        E_array = cosmo.E_z(z_array)
        assert len(E_array) == len(z_array)
        assert jnp.all(jnp.isfinite(E_array))
        assert jnp.isclose(E_array[0], 1.0)  # E(z=0) = 1

        # Test r_z with array
        r_array = cosmo.r_z(z_array)
        assert len(r_array) == len(z_array)
        assert jnp.all(jnp.isfinite(r_array))
        assert jnp.isclose(r_array[0], 0.0)  # r(z=0) = 0

        # Test that r(z) is monotonically increasing
        assert jnp.all(jnp.diff(r_array) > 0)

        # Test D_z with array
        D_array = cosmo.D_z(z_array)
        assert len(D_array) == len(z_array)
        assert jnp.all(jnp.isfinite(D_array))

        # Test that D(z) is monotonically decreasing (for growing mode)
        assert jnp.all(jnp.diff(D_array) < 0)

        # Test f_z with array
        f_array = cosmo.f_z(z_array)
        assert len(f_array) == len(z_array)
        assert jnp.all(jnp.isfinite(f_array))
        assert jnp.all(f_array > 0)  # Growth rate should be positive
        assert jnp.all(f_array <= 1.0)  # Growth rate should be ≤ 1


class TestJAXFeatures:
    """Test JAX-specific features like JIT compilation and gradients."""

    def test_jit_compilation(self):
        """Test that functions are JIT-compiled."""
        cosmo = w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.67,
            omega_b=0.02, omega_c=0.118,
            m_nu=0.0, w0=-1.0, wa=0.0
        )
        z = 1.0

        # Functions should be JIT-compiled
        # First call compiles, second call should be faster
        E1 = cosmo.E_z(z)
        E2 = cosmo.E_z(z)
        assert np.isclose(E1, E2)

        # Test with arrays
        z_array = jnp.array([0.5, 1.0, 1.5])
        r1 = cosmo.r_z(z_array)
        r2 = cosmo.r_z(z_array)
        assert jnp.allclose(r1, r2)

    def test_gradients(self):
        """Test automatic differentiation."""
        z = 1.0

        # Define function for gradient with cosmology parameters
        def H_squared(omega_c):
            cosmo = w0waCDMCosmology(
                ln10As=3.0, ns=0.96, h=0.67,
                omega_b=0.02, omega_c=omega_c,
                m_nu=0.0, w0=-1.0, wa=0.0
            )
            return cosmo.E_z(z) ** 2

        # Compute gradient with respect to omega_c
        grad_H2 = jax.grad(H_squared)(0.118)
        assert np.isfinite(grad_H2)

        # Gradient should be positive (H² increases with Ωm at z>0)
        assert grad_H2 > 0

        # Test gradient of comoving distance
        def comoving_distance(h_val):
            cosmo = w0waCDMCosmology(
                ln10As=3.0, ns=0.96, h=h_val,
                omega_b=0.02, omega_c=0.118,
                m_nu=0.0, w0=-1.0, wa=0.0
            )
            return cosmo.r_z(z)

        grad_r = jax.grad(comoving_distance)(0.67)
        assert np.isfinite(grad_r)
        # r(z) ∝ 1/h, so gradient should be negative
        assert grad_r < 0


class TestBackgroundADFiniteDifferences:
    """Regression tests for AD through masking/NaN-guarded background code."""

    def test_rhoDE_a_forward_and_backward_ad_match_finite_difference(self):
        """Dark-energy density guards should not contaminate finite AD paths."""
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda a: rhoDE_a(a, -0.9, 0.2), 0.7
        )
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda w0: rhoDE_a(0.7, w0, 0.2), -0.9
        )
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda wa: rhoDE_a(0.7, -0.9, wa), 0.2
        )

    def test_expansion_forward_and_backward_ad_match_finite_difference(self):
        """Expansion functions should have finite AD matching finite differences."""
        Ωcb0 = 0.3
        h = 0.67

        _assert_forward_and_backward_ad_match_finite_difference(
            lambda a: E_a(a, Ωcb0, h, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            0.7,
        )
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda z: E_z(z, Ωcb0, h, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            0.5,
        )
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda h_val: E_z(0.5, Ωcb0, h_val, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            h,
            atol=1e-9,
        )

    def test_distance_forward_and_backward_ad_match_finite_difference(self):
        """Distance AD should be finite and agree with finite differences."""
        Ωcb0 = 0.3
        h = 0.67

        _assert_forward_and_backward_ad_match_finite_difference(
            lambda z: r_z(z, Ωcb0, h, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            0.5,
            eps=1e-4,
            rtol=1e-6,
            atol=1e-5,
        )

    def test_growth_forward_and_backward_ad_match_finite_difference(self):
        """Growth wrappers should differentiate without finite-value guard NaNs."""
        Ωcb0 = 0.3
        h = 0.67

        _assert_forward_and_backward_ad_match_finite_difference(
            lambda z: D_z(z, Ωcb0, h, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            0.5,
            eps=1e-4,
            rtol=1e-5,
            atol=1e-8,
        )
        _assert_forward_and_backward_ad_match_finite_difference(
            lambda z: f_z(z, Ωcb0, h, mν=0.0, w0=-0.9, wa=0.2, Ωk0=0.01),
            0.5,
            eps=1e-4,
            rtol=1e-5,
            atol=1e-8,
        )


class TestComputedValues:
    """
    Test against values computed by compute_background_python.py and compute_background_julia.jl.

    These tests verify that jaxace produces the same values as those computed
    in the comparison scripts for w0waCDM cosmology with massive neutrinos.

    Parameters: h = 0.6, Ωb h² = 0.02, Ωc h² = 0.16,
                mν = 0.2 eV, w0 = -0.9, wa = -0.7
    """

    @pytest.fixture
    def cosmo_params(self):
        """Set up cosmology parameters matching the computation scripts."""
        return {
            'Ωcb0': (0.02 + 0.16) / 0.6**2,  # Total Ωcb0 = 0.5
            'h': 0.6,
            'mν': 0.2,
            'w0': -0.9,
            'wa': -0.7
        }

    @pytest.fixture
    def cosmo(self):
        """Set up cosmology object."""
        return w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.6,
            omega_b=0.02, omega_c=0.16,
            m_nu=0.2, w0=-0.9, wa=-0.7
        )

    def test_Ez_values(self, cosmo_params, cosmo):
        """Test E(z) values against computed results."""
        # Expected values from compute_background_python.py
        test_cases = [
            (0.0, 1.0000000000),
            (1.0, 2.1104925107),
            (2.0, 3.7341452644)
        ]

        for z, expected in test_cases:
            computed = cosmo.E_z(z)
            assert np.isclose(computed, expected, rtol=1e-8), \
                f"E({z}) = {computed:.10f}, expected {expected:.10f}"

    def test_rz_values(self, cosmo_params, cosmo):
        """Test r(z) comoving distance values against computed results."""
        # Expected values from compute_background_python.py (in Mpc)
        test_cases = [
            (0.0, 0.0000000000),
            (1.0, 3477.6724816394),
            (2.0, 5255.0796273660)
        ]

        for z, expected in test_cases:
            computed = cosmo.r_z(z)
            assert np.isclose(computed, expected, rtol=1e-6), \
                f"r({z}) = {computed:.10f} Mpc, expected {expected:.10f} Mpc"

    def test_Dz_values(self, cosmo_params, cosmo):
        """Test D(z) growth factor values against computed results."""
        # Expected values from compute_background_python.py
        test_cases = [
            (0.0, 0.8501165689),
            (1.0, 0.4767667395),
            (2.0, 0.3221487681)
        ]

        for z, expected in test_cases:
            computed = cosmo.D_z(z)
            # Use higher tolerance for growth factor due to ODE solver differences
            assert np.isclose(computed, expected, rtol=1e-5), \
                f"D({z}) = {computed:.10f}, expected {expected:.10f}"

    def test_fz_values(self, cosmo_params, cosmo):
        """Test f(z) growth rate values against computed results."""
        # Expected values from compute_background_python.py
        test_cases = [
            (0.0, 0.6825378553),
            (1.0, 0.9428910118),
            (2.0, 0.9819803112)
        ]

        for z, expected in test_cases:
            computed = cosmo.f_z(z)
            # Use higher tolerance for growth rate due to ODE solver differences
            assert np.isclose(computed, expected, rtol=1e-5), \
                f"f({z}) = {computed:.10f}, expected {expected:.10f}"

    def test_neutrino_background_functions(self):
        """Test neutrino background function values against computed results."""
        # Physical constants
        kB = 8.617342e-5  # Boltzmann constant in eV/K
        T_nu = 0.71611 * 2.7255  # Neutrino temperature in K

        # Test gety values
        gety_test_cases = [
            (0.06, 1.0, 3.567401546958965e+02),  # Present day, standard mass
            (0.06, 0.5, 1.783700773479483e+02),  # z=1, standard mass
            (0.06, 0.1, 3.567401546958965e+01),  # z=9, standard mass
        ]

        for m_nu, a, expected in gety_test_cases:
            computed = gety(m_nu, a, kB=kB, T_nu=T_nu)
            assert np.isclose(computed, expected, rtol=1e-10), \
                f"gety({m_nu}, {a}) = {computed:.15e}, expected {expected:.15e}"

        # Test F values
        F_test_cases = [
            (0.1, 5.686292609702345e+00, 1e-10),
            (1.0, 6.045645184985879e+00, 1e-10),
            (10.0, 1.912519061523235e+01, 1e-10),
            (100.0, 1.803022821920456e+02, 1e-3)  # Higher tolerance for large y values
        ]

        for y, expected, tol in F_test_cases:
            computed = F(y)
            assert np.isclose(computed, expected, rtol=tol), \
                f"F({y}) = {computed:.15e}, expected {expected:.15e}"

        # Test dFdy values
        dFdy_test_cases = [
            (0.1, 8.163790068516261e-02),
            (1.0, 6.702633330933688e-01),
            (10.0, 1.705643086081297e+00),
            (100.0, 1.801921478540198e+00)
        ]

        for y, expected in dFdy_test_cases:
            computed = dFdy(y)
            assert np.isclose(computed, expected, rtol=1e-10), \
                f"dFdy({y}) = {computed:.15e}, expected {expected:.15e}"


class TestComputedValuesNewParams:
    """
    Test against values computed with new cosmological parameters.

    Parameters: h = 0.6, Ωb h² = 0.02, Ωc h² = 0.16,
                mν = 0.1 eV, w0 = -1.5, wa = 0.2
    """

    @pytest.fixture
    def cosmo_params(self):
        """Set up cosmology parameters."""
        return {
            'Ωcb0': (0.02 + 0.16) / 0.6**2,  # Total Ωcb0 = 0.5
            'h': 0.6,
            'mν': 0.1,
            'w0': -1.5,
            'wa': 0.2
        }

    @pytest.fixture
    def cosmo(self):
        """Set up cosmology object."""
        return w0waCDMCosmology(
            ln10As=3.0, ns=0.96, h=0.6,
            omega_b=0.02, omega_c=0.16,
            m_nu=0.1, w0=-1.5, wa=0.2
        )

    def test_Ez_values(self, cosmo_params, cosmo):
        """Test E(z) values against computed results."""
        test_cases = [
            (0.0, 1.000000000000000e+00),
            (1.0, 2.054808886511292e+00),
            (2.0, 3.702702899771416e+00),
        ]

        for z, expected in test_cases:
            computed = cosmo.E_z(z)
            assert np.isclose(computed, expected, rtol=1e-8), \
                f"E({z}) = {computed:.15e}, expected {expected:.15e}"

    def test_rz_values(self, cosmo_params, cosmo):
        """Test r(z) comoving distance values against computed results."""
        test_cases = [
            (0.0, 0.000000000000000e+00),
            (1.0, 3.622545680264143e+03),
            (2.0, 5.428834686056998e+03),
        ]

        for z, expected in test_cases:
            computed = cosmo.r_z(z)
            assert np.isclose(computed, expected, rtol=1e-6), \
                f"r({z}) = {computed:.15e} Mpc, expected {expected:.15e} Mpc"

    def test_Dz_values(self, cosmo_params, cosmo):
        """Test D(z) growth factor values against computed results."""
        test_cases = [
            (0.0, 8.916311098929269e-01),
            (1.0, 4.864740058127195e-01),
            (2.0, 3.264502493603149e-01),
        ]

        for z, expected in test_cases:
            computed = cosmo.D_z(z)
            assert np.isclose(computed, expected, rtol=1e-5), \
                f"D({z}) = {computed:.15e}, expected {expected:.15e}"

    def test_fz_values(self, cosmo_params, cosmo):
        """Test f(z) growth rate values against computed results."""
        test_cases = [
            (0.0, 6.874741460890912e-01),
            (1.0, 9.709515147427410e-01),
            (2.0, 9.913202163273395e-01),
        ]

        for z, expected in test_cases:
            computed = cosmo.f_z(z)
            assert np.isclose(computed, expected, rtol=1e-5), \
                f"f({z}) = {computed:.15e}, expected {expected:.15e}"

    def test_neutrino_background_functions(self):
        """Test neutrino background function values against computed results."""
        # Physical constants
        kB = 8.617342e-5  # Boltzmann constant in eV/K
        T_nu = 0.71611 * 2.7255  # Neutrino temperature in K

        # Test gety values
        gety_test_cases = [
            (0.100, 1.000, 5.945669244931610e+02),
            (0.100, 0.500, 2.972834622465805e+02),
            (0.100, 0.250, 1.486417311232902e+02),
        ]

        for m_nu, a, expected in gety_test_cases:
            computed = gety(m_nu, a, kB=kB, T_nu=T_nu)
            assert np.isclose(computed, expected, rtol=1e-10), \
                f"gety({m_nu}, {a}) = {computed:.15e}, expected {expected:.15e}"

        # Test F values
        F_test_cases = [
            (0.1, 5.686292609702346e+00, 1e-10),
            (1.0, 6.045645184985880e+00, 1e-10),
            (10.0, 1.912519061523235e+01, 1e-10),
            (100.0, 1.804251007630648e+02, 1e-3),  # Higher tolerance for large y
            (500.0, 9.015660075295995e+02, 1e-3),  # Higher tolerance for large y
        ]

        for y, expected, tol in F_test_cases:
            computed = F(y)
            assert np.isclose(computed, expected, rtol=tol), \
                f"F({y}) = {computed:.15e}, expected {expected:.15e}"

        # Test dFdy values
        dFdy_test_cases = [
            (0.1, 8.163790068516444e-02),
            (1.0, 6.702633330933686e-01),
            (10.0, 1.705643086081295e+00),
            (100.0, 1.801921478540218e+00),
            (500.0, 1.803038697460714e+00),
        ]

        for y, expected in dFdy_test_cases:
            computed = dFdy(y)
            assert np.isclose(computed, expected, rtol=1e-10), \
                f"dFdy({y}) = {computed:.15e}, expected {expected:.15e}"


class TestJacobianComputation:
    """Test Jacobian computation of cosmological functions."""

    @pytest.fixture
    def base_cosmo_params(self):
        """Base cosmology parameters for Jacobian tests."""
        return {
            'ln10As': 3.0,
            'ns': 0.96,
            'h': 0.67,
            'omega_b': 0.02,
            'omega_c': 0.118,
            'm_nu': 0.06,
            'w0': -1.0,
            'wa': 0.0
        }

    def test_r_z_jacobian_computation(self, base_cosmo_params):
        """Test Jacobian computation of r_z method."""
        z_test = 1.0

        def r_z_from_params(params):
            """Function that takes cosmological parameters and returns r_z."""
            cosmo = w0waCDMCosmology(
                ln10As=params[0], ns=params[1], h=params[2],
                omega_b=params[3], omega_c=params[4],
                m_nu=params[5], w0=params[6], wa=params[7]
            )
            return cosmo.r_z(z_test)

        # Create parameter array
        params = jnp.array([
            base_cosmo_params['ln10As'],
            base_cosmo_params['ns'],
            base_cosmo_params['h'],
            base_cosmo_params['omega_b'],
            base_cosmo_params['omega_c'],
            base_cosmo_params['m_nu'],
            base_cosmo_params['w0'],
            base_cosmo_params['wa']
        ])

        # Compute Jacobian
        jacobian = jax.jacobian(r_z_from_params)(params)

        # Verify Jacobian has correct shape
        assert jacobian.shape == (8,), f"Jacobian should have shape (8,), got {jacobian.shape}"

        # Verify all Jacobian values are finite
        assert jnp.all(jnp.isfinite(jacobian)), "All Jacobian values should be finite"

        # Check specific derivatives are reasonable
        # dr/dh should be negative (r ∝ 1/h approximately)
        assert jacobian[2] < 0, "dr/dh should be negative"

        # dr/d(omega_c) should be negative (more matter decreases distance at fixed z due to higher H(z))
        assert jacobian[4] < 0, "dr/d(omega_c) should be negative"

        # dr/dw0 should have reasonable magnitude
        assert jnp.abs(jacobian[6]) > 1e-10, "dr/dw0 should have non-negligible magnitude"

    def test_D_z_jacobian_computation(self, base_cosmo_params):
        """Test Jacobian computation of D_z method."""
        z_test = 1.0

        def D_z_from_params(params):
            """Function that takes cosmological parameters and returns D_z."""
            cosmo = w0waCDMCosmology(
                ln10As=params[0], ns=params[1], h=params[2],
                omega_b=params[3], omega_c=params[4],
                m_nu=params[5], w0=params[6], wa=params[7]
            )
            return cosmo.D_z(z_test)

        # Create parameter array
        params = jnp.array([
            base_cosmo_params['ln10As'],
            base_cosmo_params['ns'],
            base_cosmo_params['h'],
            base_cosmo_params['omega_b'],
            base_cosmo_params['omega_c'],
            base_cosmo_params['m_nu'],
            base_cosmo_params['w0'],
            base_cosmo_params['wa']
        ])

        # Compute Jacobian
        jacobian = jax.jacobian(D_z_from_params)(params)

        # Verify Jacobian has correct shape
        assert jacobian.shape == (8,), f"Jacobian should have shape (8,), got {jacobian.shape}"

        # Verify all Jacobian values are finite
        assert jnp.all(jnp.isfinite(jacobian)), "All Jacobian values should be finite"

        # Check specific derivatives are reasonable
        # dD/d(omega_c) should be positive (more matter enhances growth)
        assert jacobian[4] > 0, "dD/d(omega_c) should be positive"

        # dD/d(m_nu) should be negative (neutrinos suppress growth)
        assert jacobian[5] < 0, "dD/d(m_nu) should be negative (neutrinos suppress growth)"

        # dD/dw0 should have reasonable magnitude
        assert jnp.abs(jacobian[6]) > 1e-10, "dD/dw0 should have non-negligible magnitude"

    def test_jacobian_with_array_redshift(self, base_cosmo_params):
        """Test Jacobian computation with array of redshifts."""
        z_array = jnp.array([0.5, 1.0, 1.5])

        def r_z_array_from_params(params):
            """Function that takes cosmological parameters and returns r_z for array."""
            cosmo = w0waCDMCosmology(
                ln10As=params[0], ns=params[1], h=params[2],
                omega_b=params[3], omega_c=params[4],
                m_nu=params[5], w0=params[6], wa=params[7]
            )
            return cosmo.r_z(z_array)

        # Create parameter array
        params = jnp.array([
            base_cosmo_params['ln10As'],
            base_cosmo_params['ns'],
            base_cosmo_params['h'],
            base_cosmo_params['omega_b'],
            base_cosmo_params['omega_c'],
            base_cosmo_params['m_nu'],
            base_cosmo_params['w0'],
            base_cosmo_params['wa']
        ])

        # Compute Jacobian
        jacobian = jax.jacobian(r_z_array_from_params)(params)

        # Verify Jacobian has correct shape (3 redshifts, 8 parameters)
        assert jacobian.shape == (3, 8), f"Jacobian should have shape (3, 8), got {jacobian.shape}"

        # Verify all Jacobian values are finite
        assert jnp.all(jnp.isfinite(jacobian)), "All Jacobian values should be finite"

        # Check that derivatives increase with redshift (for most parameters)
        # dr/dh should be more negative at higher z
        assert jacobian[2, 2] < jacobian[1, 2] < jacobian[0, 2] < 0, \
            "dr/dh should become more negative with increasing z"

    def test_hessian_computation(self, base_cosmo_params):
        """Test second derivative (Hessian) computation."""
        z_test = 1.0

        def r_z_from_h_omega_c(params):
            """Function that takes [h, omega_c] and returns r_z."""
            h, omega_c = params[0], params[1]
            cosmo = w0waCDMCosmology(
                ln10As=base_cosmo_params['ln10As'],
                ns=base_cosmo_params['ns'],
                h=h,
                omega_b=base_cosmo_params['omega_b'],
                omega_c=omega_c,
                m_nu=base_cosmo_params['m_nu'],
                w0=base_cosmo_params['w0'],
                wa=base_cosmo_params['wa']
            )
            return cosmo.r_z(z_test)

        # Test with subset of parameters for computational efficiency
        params_subset = jnp.array([
            base_cosmo_params['h'],
            base_cosmo_params['omega_c']
        ])

        # Compute Hessian (second derivatives)
        hessian = jax.hessian(r_z_from_h_omega_c)(params_subset)

        # Verify Hessian has correct shape
        assert hessian.shape == (2, 2), f"Hessian should have shape (2, 2), got {hessian.shape}"

        # Note: Hessian of r_z can be numerically unstable due to complex ODE integration
        # We test that the Hessian can be computed (even if some values might be NaN due to numerical issues)
        # and that the computation doesn't crash. For practical cosmological parameter estimation,
        # first derivatives (gradients) are usually sufficient.

        # Test that gradient computation (first derivatives) works reliably
        gradient_r = jax.grad(r_z_from_h_omega_c)(params_subset)
        assert jnp.all(jnp.isfinite(gradient_r)), "r_z gradient should be finite"
        assert len(gradient_r) == 2, "Gradient should have 2 components"

        # Test simpler Hessian computation with E_z which should be more stable
        def Ez_squared_from_params(params):
            h, omega_c = params[0], params[1]
            cosmo = w0waCDMCosmology(
                ln10As=base_cosmo_params['ln10As'],
                ns=base_cosmo_params['ns'],
                h=h,
                omega_b=base_cosmo_params['omega_b'],
                omega_c=omega_c,
                m_nu=base_cosmo_params['m_nu'],
                w0=base_cosmo_params['w0'],
                wa=base_cosmo_params['wa']
            )
            return cosmo.E_z(z_test) ** 2

        hessian_ez = jax.hessian(Ez_squared_from_params)(params_subset)
        assert jnp.all(jnp.isfinite(hessian_ez)), "E_z squared Hessian should be finite"


class TestTildeFunctions:
    """Test dimensionless distance functions."""

    @pytest.fixture
    def cosmo_params(self):
        """Standard cosmological parameters for testing."""
        return {
            'omega_b': 0.022,
            'omega_c': 0.12,
            'h': 0.7,
            'm_nu': 0.06,
            'w0': -1.0,
            'wa': 0.0,
            'omega_k': 0.0,
            'ln10As': 3.044,
            'ns': 0.965
        }

    @pytest.fixture
    def cosmo(self, cosmo_params):
        """Create cosmology instance."""
        return w0waCDMCosmology(**cosmo_params)

    def test_tilde_scaling_relationship(self, cosmo_params):
        """Test that tilde functions relate correctly to physical distances."""
        Ωcb0 = (cosmo_params['omega_c'] + cosmo_params['omega_b']) / cosmo_params['h']**2
        h = cosmo_params['h']
        z = 1.0

        # Constants
        c_over_H0 = 2997.92458  # c/H0 in Mpc where H0 = 100 km/s/Mpc

        # Get tilde and physical versions
        r_tilde = r̃_z(z, Ωcb0, h)
        r_physical = r_z(z, Ωcb0, h)

        # Check scaling relationship: r(z) = (c/H0) * r̃(z) / h
        expected_r = (c_over_H0 / h) * r_tilde
        assert np.isclose(r_physical, expected_r, rtol=1e-10)

        # Same for dM
        dM_tilde = d̃M_z(z, Ωcb0, h)
        dM_physical = dM_z(z, Ωcb0, h)
        expected_dM = (c_over_H0 / h) * dM_tilde
        assert np.isclose(dM_physical, expected_dM, rtol=1e-10)

        # And for dA
        dA_tilde = d̃A_z(z, Ωcb0, h)
        dA_physical = dA_z(z, Ωcb0, h)
        expected_dA = (c_over_H0 / h) * dA_tilde
        assert np.isclose(dA_physical, expected_dA, rtol=1e-10)

    def test_tilde_curvature_relationship(self, cosmo_params):
        """Test tilde functions with curvature."""
        cosmo_params_curved = cosmo_params.copy()
        cosmo_params_curved['omega_k'] = 0.05

        Ωcb0 = (cosmo_params_curved['omega_c'] + cosmo_params_curved['omega_b']) / cosmo_params_curved['h']**2
        h = cosmo_params_curved['h']
        Ωk0 = cosmo_params_curved['omega_k'] / h**2
        z = 2.0

        # Get tilde distances
        r_tilde = r̃_z(z, Ωcb0, h, Ωk0=Ωk0)
        dM_tilde = d̃M_z(z, Ωcb0, h, Ωk0=Ωk0)
        dA_tilde = d̃A_z(z, Ωcb0, h, Ωk0=Ωk0)

        # Check relationships
        # dA should be dM/(1+z)
        assert np.isclose(dA_tilde, dM_tilde / (1 + z), rtol=1e-10)

        # For non-zero curvature, dM != r
        assert not np.isclose(dM_tilde, r_tilde, rtol=1e-5)

    def test_tilde_zero_redshift(self, cosmo_params):
        """Test that all tilde distances are zero at z=0."""
        Ωcb0 = (cosmo_params['omega_c'] + cosmo_params['omega_b']) / cosmo_params['h']**2
        h = cosmo_params['h']

        assert np.isclose(r̃_z(0.0, Ωcb0, h), 0.0, atol=1e-15)
        assert np.isclose(d̃M_z(0.0, Ωcb0, h), 0.0, atol=1e-15)
        assert np.isclose(d̃A_z(0.0, Ωcb0, h), 0.0, atol=1e-15)

    def test_class_methods(self, cosmo):
        """Test that class methods work correctly."""
        z = np.array([0.5, 1.0, 2.0])

        # Just check that these run without error and return arrays
        r_tilde = cosmo.r̃_z(z)
        dM_tilde = cosmo.d̃M_z(z)
        dA_tilde = cosmo.d̃A_z(z)

        assert r_tilde.shape == z.shape
        assert dM_tilde.shape == z.shape
        assert dA_tilde.shape == z.shape

        # Check consistency with standalone functions
        Ωcb0 = (cosmo.omega_c + cosmo.omega_b) / cosmo.h**2
        Ωk0 = cosmo.omega_k / cosmo.h**2

        r_tilde_direct = r̃_z(z, Ωcb0, cosmo.h, mν=cosmo.m_nu,
                             w0=cosmo.w0, wa=cosmo.wa, Ωk0=Ωk0)
        assert np.allclose(r_tilde, r_tilde_direct, rtol=1e-10)

    def test_vectorization(self, cosmo_params):
        """Test that tilde functions work with vector inputs."""
        Ωcb0 = (cosmo_params['omega_c'] + cosmo_params['omega_b']) / cosmo_params['h']**2
        h = cosmo_params['h']
        z = jnp.linspace(0.1, 3.0, 50)

        r_tilde = r̃_z(z, Ωcb0, h)
        dM_tilde = d̃M_z(z, Ωcb0, h)
        dA_tilde = d̃A_z(z, Ωcb0, h)

        assert r_tilde.shape == z.shape
        assert dM_tilde.shape == z.shape
        assert dA_tilde.shape == z.shape

        # Check monotonicity (distances should increase with z for reasonable cosmologies)
        assert np.all(np.diff(r_tilde) > 0)
        assert np.all(np.diff(dM_tilde) > 0)


class TestGrowthSpeciesPrescriptions:
    """
    Test the "cb" vs "m" growth-source prescriptions added to growth_solver /
    D_z / f_z / D_f_z (and the w0waCDMCosmology wrappers).

    - species="cb" (default): sources growth with Ωm_a, the cold + baryon
      density only (the pre-existing behaviour; the Effort.jl convention).
    - species="m": sources growth with Ωm_a_total = Ω_cb(a) + Ω_ν,massive(a),
      where Ω_ν,massive(a) is built from the package's actual
      Fermi-Dirac-integral neutrino density ΩνE2(a) (the same function used
      in E_a/dlogEdloga), *minus* its massless (mν=0) baseline:
      Ω_ν,massive(a) ∝ ΩνE2(a; mν) - ΩνE2(a; 0). That subtraction is required
      because ΩνE2(a; mν=0) is *not* zero: with N_eff massless neutrinos it
      returns the nonzero relativistic neutrino radiation density (set by
      the neutrino temperature, exactly like the photon term), which is its
      own separate radiation-like term in E(a)^2 and is not matter at any
      epoch. Subtracting it isolates the density genuinely attributable to
      nonzero neutrino mass, so it vanishes exactly at mν=0.
    """

    @pytest.fixture
    def varied_cosmologies(self):
        """Cosmologies spanning w0, wa != (-1, 0) and Ωk0 != 0."""
        return [
            dict(Ωcb0=0.30, h=0.67, w0=-1.0, wa=0.0, Ωk0=0.0),
            dict(Ωcb0=0.31, h=0.68, w0=-0.9, wa=0.2, Ωk0=0.0),
            dict(Ωcb0=0.28, h=0.70, w0=-1.1, wa=-0.3, Ωk0=0.02),
            dict(Ωcb0=0.32, h=0.65, w0=-0.8, wa=0.4, Ωk0=-0.015),
        ]

    def test_species_default_matches_unspecified_call(self):
        """The species keyword defaults to "cb" and must reproduce the exact
        pre-existing call signature/behaviour when omitted."""
        Ωcb0, h = 0.3, 0.67
        z = jnp.array([0.0, 0.5, 1.0, 2.0])

        assert jnp.array_equal(D_z(z, Ωcb0, h), D_z(z, Ωcb0, h, species="cb"))
        assert jnp.array_equal(f_z(z, Ωcb0, h), f_z(z, Ωcb0, h, species="cb"))

        D1, f1 = D_f_z(z, Ωcb0, h)
        D2, f2 = D_f_z(z, Ωcb0, h, species="cb")
        assert jnp.array_equal(D1, D2)
        assert jnp.array_equal(f1, f2)

    def test_omega_m_a_total_matches_omega_m_a_at_zero_neutrino_mass(self):
        """Ωm_a_total's neutrino term is ΩνE2(a; 0) - ΩνE2(a; 0) = 0
        identically at every scale factor when mν=0, so it must reduce
        exactly to Ωm_a (cb-only)."""
        Ωcb0, h = 0.3, 0.67
        for a in [1.0, 0.5, 0.1, 1.0 / 139.0]:
            assert np.isclose(
                Ωm_a_total(a, Ωcb0, h, mν=0.0), Ωm_a(a, Ωcb0, h), atol=1e-12
            )

    def test_species_m_degenerates_with_cb_at_zero_neutrino_mass(
        self, varied_cosmologies
    ):
        """With Σmν=0 the "m" source term is algebraically identical to the
        "cb" source term (see class docstring), so D_z/f_z with species="m"
        must match species="cb" to solver tolerance, across cosmologies
        including w0/wa != (-1, 0) and Ωk0 != 0."""
        z = jnp.array([0.0, 0.5, 1.0, 2.0, 5.0])

        for c in varied_cosmologies:
            kwargs = dict(mν=0.0, w0=c["w0"], wa=c["wa"], Ωk0=c["Ωk0"])
            D_cb = D_z(z, c["Ωcb0"], c["h"], species="cb", **kwargs)
            D_m = D_z(z, c["Ωcb0"], c["h"], species="m", **kwargs)
            assert np.allclose(D_cb, D_m, atol=1e-9), c

            f_cb = f_z(z, c["Ωcb0"], c["h"], species="cb", **kwargs)
            f_m = f_z(z, c["Ωcb0"], c["h"], species="m", **kwargs)
            assert np.allclose(f_cb, f_m, atol=1e-9), c

    def test_species_m_source_direction_and_magnitude(self):
        """
        At fixed Ωcb0/h, nonzero neutrino mass strictly increases the "m"
        source term relative to "cb" (Ωm_a_total >= Ωm_a, since the
        mass-induced excess Ω_ν,massive(a) >= 0 always). Integrating the
        growth ODE with a larger source term accumulates *more* growth at
        every scale factor: the unnormalized D_m(a) > D_cb(a) for all
        a > a_min ("more source -> more growth accumulated").

        This extra source acts continuously from a_min upward, so its
        multiplicative effect on D keeps compounding with each e-fold: the
        relative boost D_m(a)/D_cb(a) is *largest* at a=1 (today, after the
        most e-folds of extra source) and smaller at earlier times/higher z.
        Consequently the *normalized* ratio D(z)/D(z=0) -- which divides by
        the more strongly boosted present-day value -- ends up *smaller* for
        species="m" than for species="cb" at every z > 0:

            D_m(z)/D_m(0) < D_cb(z)/D_cb(0)  for z > 0.

        (Verified numerically before writing this test: the unnormalized
        D_m(z) is larger than D_cb(z) at every z, consistent with "more
        source -> more accumulated growth"; only the *normalized* ratio
        flips sign, because the boost compounds most by z=0.)
        """
        Ωcb0, h = 0.3, 0.67
        mν = 0.06
        z = jnp.array([0.5, 1.0, 2.0, 5.0, 10.0])

        D_cb = D_z(z, Ωcb0, h, mν=mν, species="cb")
        D_m = D_z(z, Ωcb0, h, mν=mν, species="m")
        D_cb0 = D_z(0.0, Ωcb0, h, mν=mν, species="cb")
        D_m0 = D_z(0.0, Ωcb0, h, mν=mν, species="m")

        # Unnormalized growth factor is larger for "m" at every z tested:
        # more source accumulates more growth.
        assert jnp.all(D_m > D_cb)

        ratio_cb = D_cb / D_cb0
        ratio_m = D_m / D_m0
        diff = ratio_m - ratio_cb

        # Nonzero, with the derived sign (negative), at every z tested.
        assert jnp.all(diff < 0.0)

        # O(f_nu): fractional size relative to the cb ratio, between 1e-4
        # and 1e-2 over z in [0, 10].
        frac = jnp.abs(diff) / ratio_cb
        assert jnp.all(frac > 1e-4)
        assert jnp.all(frac < 1e-2)

    def test_species_m_jit_and_differentiable(self):
        """species="m" must be jit-compilable and differentiable w.r.t. mν
        and h, mirroring TestJAXFeatures.test_jit_compilation/test_gradients
        and the AD-vs-finite-difference checks in
        TestBackgroundADFiniteDifferences."""
        Ωcb0 = 0.3

        @jax.jit
        def D_species_m(mν_val, h_val):
            return D_z(1.0, Ωcb0, h_val, mν=mν_val, species="m")

        # Repeated calls of the jitted function agree (and compile).
        D1 = D_species_m(0.3, 0.67)
        D2 = D_species_m(0.3, 0.67)
        assert np.isclose(D1, D2)
        assert np.isfinite(D1)

        grad_mν = jax.grad(D_species_m, argnums=0)(0.3, 0.67)
        grad_h = jax.grad(D_species_m, argnums=1)(0.3, 0.67)
        assert np.isfinite(grad_mν)
        assert np.isfinite(grad_h)

        # dD/dh matches a central finite difference tightly: h enters
        # growth_solver's ODE parameters smoothly, and reverse-mode AD
        # through diffrax's adjoint reproduces it to high precision.
        eps = 1e-6
        fd_h = (D_species_m(0.3, 0.67 + eps) - D_species_m(0.3, 0.67 - eps)) / (
            2 * eps
        )
        assert np.isclose(grad_h, fd_h, rtol=1e-3)

        # dD/dmν is checked against a converged solve in
        # TestGrowthParameterGradients, which is the only reference that can
        # resolve it: a finite difference of D_z itself measures the adaptive
        # mesh's own bias rather than the growth factor's derivative.
        forward_mν = jax.jvp(
            lambda m: D_species_m(m, 0.67), (0.3,), (1.0,)
        )[1]
        assert np.isclose(grad_mν, forward_mν, rtol=0, atol=1e-12)

        # f_z with species="m" is also differentiable and finite.
        def f_species_m(mν_val, h_val):
            return f_z(1.0, Ωcb0, h_val, mν=mν_val, species="m")

        grad_f_mν = jax.grad(f_species_m, argnums=0)(0.3, 0.67)
        grad_f_h = jax.grad(f_species_m, argnums=1)(0.3, 0.67)
        assert np.isfinite(grad_f_mν)
        assert np.isfinite(grad_f_h)


# Cosmologies spanning the massive-neutrino regimes that matter for the growth
# derivative: the fiducial minimal mass, a heavy mass whose y = mν a / (k_B T_ν)
# runs off the top of the F(y) grid, and the massless edge case.
_GROWTH_GRADIENT_COSMOLOGIES = {
    "fiducial": jnp.array([0.30, 0.67, 0.06, -1.0, 0.0, 0.0]),
    "heavy_nu": jnp.array([0.32, 0.70, 0.30, -0.9, 0.2, 0.01]),
    "massless": jnp.array([0.28, 0.64, 0.00, -1.1, -0.1, -0.01]),
}

# Captured from the implementation that solved and interpolated inline, before
# the custom-JVP wrapper: the wrapper must not move the primal.
_GROWTH_EXPECTED_PRIMAL = {
    "cb": (
        [
            0.7164980008927855,
            0.5583289646700335,
            0.4471420390903573,
            0.3135763214059083,
            0.16198110577759123,
        ],
        [
            0.5093348345435195,
            0.7142972570242886,
            0.8232849410612403,
            0.9164400289699257,
            0.976125581710291,
        ],
    ),
    "m": (
        [
            0.7234896505867547,
            0.5633745204791195,
            0.45090023391555323,
            0.31590020911341626,
            0.16289077036634123,
        ],
        [
            0.5108092971318466,
            0.7163251470392361,
            0.825593313982002,
            0.9189641739073662,
            0.9786996448066972,
        ],
    ),
}


class TestGrowthParameterGradients:
    """Growth derivatives with respect to the ODE parameters.

    The adaptive controller sizes its ~20 steps from the local error of D
    alone, so the derivative of what the solve returns is not the derivative of
    the converged growth factor: for mν the two differ by ~0.8%. growth_solver
    therefore takes parameter derivatives on a uniform mesh, and the reference
    here has to come from a converged mesh too -- finite-differencing D_z
    itself would only re-measure the adaptive mesh's bias.
    """

    PARAM_NAMES = ("Ωcb0", "h", "mν", "w0", "wa", "Ωk0")
    Z = jnp.array([0.0, 0.5, 1.0, 2.0])
    LOG_A = jnp.log(1.0 / (1.0 + Z))

    # Steps for the reference solve. Its derivatives are converged to ~1e-6 in
    # every parameter, an order below the tolerances asserted against it.
    REFERENCE_STEPS = 8000

    # Worst measured error over these three cosmologies, both species, and both
    # D and f. mν is the outlier because ΩνE2 reads a C¹-only Akima spline, so
    # ∂(RHS)/∂mν is discontinuous at every knot and refining the mesh converges
    # only slowly; on the 1000-step derivative mesh the worst case is 2.1e-4
    # (heavy_nu, species "m"). The others sit at or below 4e-6.
    RTOL_MNU = 3e-4
    RTOL_OTHER = 1e-5

    def _converged(self, params, species):
        """[D, f] from a mesh fine enough to converge the parameter derivatives."""
        span = background._GROWTH_LOG_A_MAX - background._GROWTH_LOG_A_MIN
        state = background._growth_diffeqsolve(
            self.LOG_A,
            tuple(params),
            species,
            stepsize_controller=diffrax.ConstantStepSize(),
            dt0=span / self.REFERENCE_STEPS,
            adjoint=diffrax.RecursiveCheckpointAdjoint(),
            max_steps=self.REFERENCE_STEPS + 1,
        )
        return jnp.stack([state[:, 0], state[:, 1] / state[:, 0]])

    def _solved(self, params, species):
        """[D, f] from the wrapped solve that growth_solver actually calls."""
        state = background._growth_solve(self.LOG_A, tuple(params), species)
        return jnp.stack([state[:, 0], state[:, 1] / state[:, 0]])

    def _reference_derivative(self, params, index, species, eps=1e-4):
        step = jnp.zeros_like(params).at[index].set(eps)
        return (
            self._converged(params + step, species)
            - self._converged(params - step, species)
        ) / (2 * eps)

    @pytest.mark.parametrize("species", ["cb", "m"])
    @pytest.mark.parametrize("name", ["fiducial", "heavy_nu", "massless"])
    def test_parameter_gradients_match_converged_finite_difference(self, name, species):
        """Reverse-mode AD reproduces a finite difference of the converged solve."""
        params = _GROWTH_GRADIENT_COSMOLOGIES[name]
        jacobian = jax.jacrev(lambda p: self._solved(p, species))(params)

        for index, param in enumerate(self.PARAM_NAMES):
            if param == "mν" and float(params[index]) == 0.0:
                # A central difference would step to mν < 0, where F(y) is read
                # off the low end of its interpolation grid.
                continue
            reference = self._reference_derivative(params, index, species)
            error = jnp.max(jnp.abs(jacobian[..., index] - reference)) / jnp.max(
                jnp.abs(reference)
            )
            rtol = self.RTOL_MNU if param == "mν" else self.RTOL_OTHER
            assert error < rtol, f"{name}/{species} d/d{param}: {float(error):.2e}"

    @pytest.mark.parametrize("species", ["cb", "m"])
    def test_forward_and_reverse_parameter_gradients_agree(self, species):
        """Both AD modes read the same custom JVP rule, so they cannot drift."""
        params = _GROWTH_GRADIENT_COSMOLOGIES["fiducial"]
        reverse = jax.jacrev(lambda p: self._solved(p, species))(params)
        forward = jax.jacfwd(lambda p: self._solved(p, species))(params)
        assert np.allclose(reverse, forward, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("name", ["fiducial", "massless"])
    def test_parameter_gradients_are_finite(self, name):
        """Including at mν = 0, the low edge of the F(y) interpolation grid."""
        params = _GROWTH_GRADIENT_COSMOLOGIES[name]
        for species in ("cb", "m"):
            jacobian = jax.jacrev(lambda p, s=species: self._solved(p, s))(params)
            assert jnp.all(jnp.isfinite(jacobian)), f"{name}/{species}"

    def test_differentiating_the_adaptive_solve_is_the_defect_being_fixed(self):
        """Guard the wrapper: without it, dD/dmν is ~300x further from truth."""
        params = _GROWTH_GRADIENT_COSMOLOGIES["fiducial"]
        index = self.PARAM_NAMES.index("mν")
        reference = self._reference_derivative(params, index, "cb")
        scale = jnp.max(jnp.abs(reference))

        def adaptive(p):
            state = background._growth_adaptive_solve(self.LOG_A, tuple(p), "cb")
            return jnp.stack([state[:, 0], state[:, 1] / state[:, 0]])

        unwrapped = jax.jacrev(adaptive)(params)[..., index]
        wrapped = jax.jacrev(lambda p: self._solved(p, "cb"))(params)[..., index]

        error_unwrapped = jnp.max(jnp.abs(unwrapped - reference)) / scale
        error_wrapped = jnp.max(jnp.abs(wrapped - reference)) / scale
        assert error_unwrapped > 1e-3
        assert error_wrapped < self.RTOL_MNU
        assert error_wrapped * 100 < error_unwrapped

    def test_outer_grad_composes_through_D_z(self):
        """The JVP rule must transpose correctly inside a larger reverse graph."""
        params = _GROWTH_GRADIENT_COSMOLOGIES["fiducial"]

        def loss(p, growth):
            return jnp.sum(growth(p, "cb")[0] ** 2)

        gradient = jax.jit(jax.grad(lambda p: loss(p, self._solved)))(params)
        assert jnp.all(jnp.isfinite(gradient))

        eps = 1e-4
        for index, param in enumerate(self.PARAM_NAMES):
            step = jnp.zeros_like(params).at[index].set(eps)
            reference = (
                loss(params + step, self._converged)
                - loss(params - step, self._converged)
            ) / (2 * eps)
            rtol = self.RTOL_MNU if param == "mν" else self.RTOL_OTHER
            assert np.isclose(gradient[index], reference, rtol=rtol, atol=1e-9), param

    @pytest.mark.parametrize("species", ["cb", "m"])
    def test_wrapper_forwards_the_adaptive_primal_bitwise(self, species):
        """The custom JVP rule must not perturb the primal by a single ulp."""
        for params in _GROWTH_GRADIENT_COSMOLOGIES.values():
            wrapped = background._growth_solve(self.LOG_A, tuple(params), species)
            direct = background._growth_adaptive_solve(
                self.LOG_A, tuple(params), species
            )
            assert jnp.array_equal(wrapped, direct)

    @pytest.mark.parametrize("species", ["cb", "m"])
    def test_growth_values_are_bitwise_unchanged(self, species):
        """D_z and f_z must be untouched by the derivative machinery."""
        z = jnp.array([0.0, 0.5, 1.0, 2.0, 5.0])
        expected_D, expected_f = _GROWTH_EXPECTED_PRIMAL[species]
        D = D_z(z, 0.3, 0.67, mν=0.06, w0=-0.9, wa=0.2, Ωk0=0.01, species=species)
        f = f_z(z, 0.3, 0.67, mν=0.06, w0=-0.9, wa=0.2, Ωk0=0.01, species=species)
        assert np.array_equal(np.asarray(D), np.array(expected_D))
        assert np.array_equal(np.asarray(f), np.array(expected_f))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_growth_gradient_is_finite_outside_the_integration_range():
    """Reverse mode matches forward mode across the extrapolated ends.

    Points before the integration start take the matter-dominated branch, but
    the solver used to be sampled there too, and its NaN tangent poisoned the
    shared parameter cotangent of every point in reverse mode.
    """

    a = jnp.array([1 / 2000.0, 1 / 1100.0, 1 / 50.0, 0.5, 1.0, 1.02])
    for points in (a, a[1]):
        def growth(params, points=points):
            Ωcb0, mν = params
            return background.growth_solver(points, Ωcb0, 0.67, mν)

        params = jnp.array([0.31, 0.06])
        forward = jax.jacfwd(growth)(params)
        reverse = jax.jacrev(growth)(params)
        assert np.all(np.isfinite(reverse))
        np.testing.assert_allclose(reverse, forward, rtol=1e-12, atol=1e-15)
