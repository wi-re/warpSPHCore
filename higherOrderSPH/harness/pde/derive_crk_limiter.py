"""Convert CRKSPH viscosity limiter constants to the frontend's r/H units.

Frontiere et al. 2017, Eqs. (51)-(53): the limiter phi_ij is multiplied by
exp(-((eta_ij - eta_crit)/eta_fold)^2) for eta_ij < eta_crit, with
eta_ij = min(r_ij/h_i, r_ij/h_j) and (eta_crit, eta_fold) = (1/n_h, 0.2) --
eta in units of the paper's smoothing scale h, n_h = points per h. For their
CRKSPH kernel (extent 4h) they use n_h = 1, i.e. h = nominal spacing dx:

* eta_crit * h = h / n_h = dx      -- the threshold sits *at* the nominal
  nearest-neighbour spacing ("in ordinary smooth regions this second
  multiplier should never activate"); this is kernel-independent;
* eta_fold * h = 0.2 h             -- 0.2 dx in their CRKSPH configuration.

The frontend (`modules/crk/limiter.py`) uses eta = r / H with H the support
*radius*, so in its units

    eta_crit = dx / H,      eta_fold = 0.2 * dx / H        ('spacing')

Here dx is the nominal spacing, dx = (m / rho)^(1/dim).

The fold is the kernel-convention-sensitive part (the paper's h is defined
per kernel). The alternative 'sigma' convention gives
eta_fold = 0.2 * (H / ks) / H = 0.2 / ks, with ks the Dehnen & Aly kernel
scale H/sigma (`sphKernelScale`) -- i.e. reading the paper's h as the D&A
smoothing scale instead of the nominal spacing. The 'spacing' convention is
the one used in the paper's CRKSPH setup.

The original measurement driver and its historical `(1/3, 0.2)` baseline
are available at Core revision `8d72e18`.
"""

from __future__ import annotations

import os
os.environ.setdefault("warpSPHCore_PRECISION", "float64")

PAPER_FOLD = 0.2          # Frontiere et al. 2017, eta_fold in units of h

# case name -> (module, case attribute, spec overrides for a cheap build)
CASES = {
    "sod":             ("warpSPH.cases.compressible.sod", "sodCase",
                        dict(scheme="CRKSPH", supportMode="KernelMeanSymmetric")),
    "sedov":           ("warpSPH.cases.compressible.sedov", "sedovCase", dict(nx=400)),
    "noh":             ("warpSPH.cases.compressible.noh", "nohCase", {}),
    "kidder":          ("warpSPH.cases.compressible.kidder", "kidderCase", {}),
    "woodwardColella": ("warpSPH.cases.compressible.woodwardColella", "woodwardColellaCase", {}),
    "linearWave":      ("warpSPH.cases.compressible.linearWave", "linearWaveCase", {}),
    "gresho":          ("warpSPH.cases.compressible.greshoVortex", "greshoVortexCase", dict(nx=64)),
    "yeeVortex":       ("warpSPH.cases.compressible.yeeVortex", "yeeVortexCase", {}),
    "kelvinHelmholtz": ("warpSPH.cases.compressible.kelvinHelmholtz", "kelvinHelmholtzCase", dict(nx=64)),
    "hydrostatic":     ("warpSPH.cases.compressible.hydrostatic", "hydrostaticCase", dict(nx=64)),
    "shearingNoh":     ("warpSPH.cases.compressible.shearingNoh", "shearingNohCase", dict(nx=64)),
    "triplePoint":     ("warpSPH.cases.compressible.triplePoint", "triplePointCase", dict(nx=64)),
    "rayleighTaylor":  ("warpSPH.cases.compressible.rayleighTaylor", "rayleighTaylorCase", dict(nx=64)),
    "sod2d":           ("warpSPH.cases.compressible.sodND", "sod2dCase",
                        dict(scheme="CRKSPH", supportMode="KernelMeanSymmetric")),
}


def derive(dx_over_H: float, ks: float | None = None) -> dict:
    """Limiter constants in the frontend's r/H units for a configuration with
    nominal-spacing-to-support ratio `dx_over_H` (= 1/n_h for H = n_h dx)."""
    out = {"spacing": (dx_over_H, PAPER_FOLD * dx_over_H)}
    if ks:
        out["sigma"] = (dx_over_H, PAPER_FOLD / ks)
    return out


def load_case(name: str):
    import importlib
    module, attr, _ = CASES[name]
    return getattr(importlib.import_module(module), attr)


def build_spec(name: str, case, **extra):
    from warpSPH.runner import CaseSpec
    _, _, over = CASES[name]
    over = {**dict(over), **extra}          # caller overrides win
    scheme = over.pop("scheme", case.scheme)
    spec = CaseSpec(caseName=case.name, scheme=scheme,
                    params=dict(case.params)).merged(**case.defaults)
    return spec.merged(**over)
