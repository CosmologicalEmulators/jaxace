"""Reference E(z), D(z) and f(z) for ``test_scalar_growth_reference``.

D and f come from an adaptive Tsit5 solve of the growth ODE at rtol=1e-12,
independent of the fixed-step solver under test. E comes from ``E_z``, whose
Fermi-Dirac integral is exact to 1e-13 (``TestFermiDiracIntegral``).

Run once from the repository root. Deliberately refuses to overwrite the fixture.
"""
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from jaxace import background
from jaxace.background import E_z

jax.config.update("jax_enable_x64", True)


def growth(z, params, species):
    """[D, f] at redshifts ``z`` from a tight adaptive solve."""
    source = background._growth_source(species)
    log_a = jnp.log(1.0 / (1.0 + z))
    order = jnp.argsort(log_a)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, u, args: background._growth_rhs(t, u, args, source)),
        diffrax.Tsit5(),
        t0=background._GROWTH_LOG_A_MIN,
        t1=background._GROWTH_LOG_A_MAX,
        dt0=0.01,
        y0=background._GROWTH_U0,
        args=params,
        saveat=diffrax.SaveAt(ts=log_a[order]),
        stepsize_controller=diffrax.PIDController(rtol=1e-12, atol=1e-15),
        max_steps=200000,
    )
    state = solution.ys[jnp.argsort(order)]
    return state[:, 0], state[:, 1] / state[:, 0]


if __name__ == "__main__":
    path = Path(__file__).parent / "data" / "growth_scalar_reference.txt"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True)
    zs = jnp.array([0., .5, 1., 3., 5.])
    rows = []
    for mass in (0., .06, .75):
        for species in ("cb", "m"):
            d, f = growth(zs, (.1424 / .67**2, .67, mass, -1.0, 0.0, 0.0), species)
            e = E_z(zs, .1424 / .67**2, .67, mν=mass)
            for i, z in enumerate(zs):
                rows.append([mass, int(species == "m"), z, e[i], d[i], f[i]])
    np.savetxt(path, rows, fmt="%.17e", header=(
        "D, f: adaptive Tsit5 growth solve, rtol=1e-12 atol=1e-15; E: E_z\n"
        "h=.67 omega_cb=.1424 w0=-1 wa=0 Omega_k=0\n"
        "scalar_mass species_m z E D_unnormalized f"))
