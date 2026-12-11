"""Massless species counted statically equal explicit zero masses."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxace.background import (
    D_f_z, E_z, r_z, w0waCDMCosmology,
)

Z = jnp.linspace(0.1, 3.0, 30)
# (Ωcb0, h, mν, w0, wa, Ωk0)
COSMOLOGIES = [
    (0.31, 0.68, 0.06, -1.0, 0.0, 0.0),
    (0.30, 0.70, 0.5, -0.9, 0.1, 0.0),
    (0.29, 0.67, 0.06, -0.8, -0.3, 0.05),
    (0.32, 0.66, 0.5, -1.0, 0.0, -0.03),
]


def _vector(fn, **kw):
    """Three species passed as masses [m, 0, 0]."""
    def call(p):
        mν = jnp.array([p[2], 0.0, 0.0])
        return fn(Z, p[0], p[1], mν=mν, w0=p[3], wa=p[4], Ωk0=p[5], **kw)
    return call


def _static(fn, **kw):
    """One mass plus two massless species counted statically."""
    def call(p):
        return fn(Z, p[0], p[1], mν=p[2], w0=p[3], wa=p[4], Ωk0=p[5],
                  n_massless_ν=2, **kw)
    return call


def _concat(fn):
    return lambda p: jnp.concatenate(fn(p))


CASES = [
    ("E_z", lambda m: m(E_z)),
    ("r_z", lambda m: m(r_z)),
    ("D_f_cb", lambda m: _concat(m(D_f_z, species="cb"))),
    ("D_f_m", lambda m: _concat(m(D_f_z, species="m"))),
]


@pytest.mark.parametrize("params", COSMOLOGIES)
@pytest.mark.parametrize("name,build", CASES, ids=[c[0] for c in CASES])
def test_static_massless_matches_zero_masses(name, build, params):
    p = jnp.array(params)
    old = build(_vector)
    new = build(_static)
    np.testing.assert_allclose(new(p), old(p), rtol=1e-14)
    j_old, j_new = jax.jacfwd(old)(p), jax.jit(jax.jacfwd(new))(p)
    scale = jnp.max(jnp.abs(j_old), axis=0)
    assert float(jnp.max(jnp.abs(j_new - j_old) / scale)) < 1e-14


def test_cosmology_field_is_forwarded():
    kw = dict(ln10As=3.0, ns=0.96, h=0.68, omega_b=0.0224, omega_c=0.12,
              omega_k=0.0, m_nu=0.06)
    Ωcb0 = (0.0224 + 0.12) / 0.68**2
    np.testing.assert_allclose(
        w0waCDMCosmology(**kw, n_massless_nu=2).E_z(Z),
        E_z(Z, Ωcb0, 0.68, mν=jnp.array([0.06, 0.0, 0.0])), rtol=1e-14)
    assert w0waCDMCosmology(**kw).n_massless_nu == 0
