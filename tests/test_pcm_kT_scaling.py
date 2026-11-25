import numpy as np
import torch

from goddard_psm.ddft_solver import DDFT_Inertia_1D_Neural


class QuadraticFunctional(torch.nn.Module):
    """Stand-in for the PCM network: beta*F_exc = sum(rho^2), returned per batch like the real model."""

    def forward(self, rho):
        return (rho ** 2).sum(dim=-1)


def _solver(kT_scaling, kBT=2.0):
    r = np.linspace(0.0, 10.0, 320, endpoint=False)
    opts_phys = {"kBT": kBT, "mS": [1.0], "gammaS": [0.1], "eta": 0.9, "nParticlesS": [6.0]}
    opts_num = {"yMin": r[0], "yMax": r[-1], "N": 64}
    return DDFT_Inertia_1D_Neural(opts_phys, opts_num, QuadraticFunctional(), r, pcm_kT_scaling=kT_scaling)


def test_pcm_chemical_potential_is_scaled_by_kT():
    """With pcm_kT_scaling the excess part of the chemical potential is kBT times the network derivative."""
    plain, scaled = _solver(False), _solver(True)
    rho = (0.6 + 0.1 * np.sin(2 * np.pi * plain.y / 10.0))[:, None]
    x = np.zeros_like(rho)   # x = kBT ln(rho) + Vext; zero isolates the excess term
    mu_plain = plain.get_chemical_potential(x, rho)
    mu_scaled = scaled.get_chemical_potential(x, rho)
    assert np.allclose(mu_scaled, plain.kBT * mu_plain, rtol=1e-6, atol=1e-8)
    assert not np.allclose(mu_scaled, mu_plain)
