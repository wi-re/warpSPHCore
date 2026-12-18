#!/usr/bin/env python3
"""PDE benchmark case registry for the Pass-2 convergence/dissipation suite.

Each entry points at a `warpSPH` frontend case (imported, never re-implemented
-- the harness convention) plus the lean-budget run parameters and the
convergence metric:

* **analytic** -- the case has a known analytic field; the metric is the L2
  field error vs that field at a fixed final time `t_star` (a clean
  observed-order signal). Used for the smooth cases with closed-form solutions
  (TGV, linearWave).
* **reference** -- the case has no clean analytic solution (or it is a
  shock/dissipation diagnostic); the metric is the L2 field error vs the
  finest-ladder run, both projected onto a common regular grid as mass-weighted
  cell averages (see `field_error.grid_l2_error`). The finest point is the
  reference, so the order is fit on the 3 coarser points. Shocks are expected
  to swamp the order (the error saturates) -- that is the diagnostic.

The `nx_ladder` is 4 points and `t_star` is the case's full simulated time;
the 2D incompressible cases cost ~nx^3 under adaptive dt, so the full run is
an overnight job (~3-4 h). The 1D cases finish in minutes and are the fast
dev/test path.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
import torch

__all__ = ["PDECase", "CASES", "tgv_analytic_velocity", "linearWave_analytic",
           "sod_exact_density", "sedov_exact_density", "gresho_exact_velocity"]


@dataclass
class PDECase:
    name: str
    module: str                       # import path of the case module
    case_attr: str                    # name of the registered Case object
    dim: int
    metric: str                       # 'analytic' | 'reference'
    nx_ladder: list                   # 4 resolutions (particles across / count)
    t_star: float                     # final simulated time
    # harness-side scheme override (None = the case's own registered scheme).
    # The frontend defaults are deliberately left untouched (they balance
    # other case families); the harness picks the scheme that best represents
    # the method under test.
    scheme: Optional[str] = None
    # harness-side case-parameter overrides (merged over the case's own
    # defaults in run_pde.build_spec) -- e.g. holding the build-time IC
    # fixed while the scheme varies.
    params: dict = field(default_factory=dict)
    # harness-side CaseSpec overrides (fields of the run spec rather than case
    # params, e.g. supportMode), merged over the case defaults in build_spec
    spec: dict = field(default_factory=dict)
    ref_nx: Optional[int] = None      # reference resolution (reference metric)
    # analytic field for the 'analytic' metric: (positions, t, params) -> (N, dim)
    analytic: Optional[Callable] = None
    # exact solution of a 'reference' case, scored *in addition* to the
    # reference metric (columns error_l1_exact / error_l2_exact, every rung
    # including the finest): (positions, t, params) -> field. Removes the
    # finite-reference bias and the per-run t_final mismatch.
    exact: Optional[Callable] = None
    # which state field the metric measures (default 'velocities')
    field: str = "velocities"
    # unforced steady / decaying flow: kinetic energy must never climb back
    # above its running minimum (checked via conservation.ke_rebound)
    ke_nonincreasing: bool = False
    notes: str = ""


# ---------------------------------------------------------------------------
# analytic fields
# ---------------------------------------------------------------------------

def tgv_analytic_velocity(positions: torch.Tensor, t: float,
                          params: dict) -> torch.Tensor:
    """2D Taylor-Green analytic velocity at time `t`.

    Mirrors the case's own initial condition (`cases/tgv.py`), with the
    viscous amplitude decay ``exp(-2 nu kTgv^2 t)`` derived from the
    vorticity equation (``nabla^2 omega = -2 kTgv^2 omega``); the KE decay
    rate ``2 nu k^2`` it implies matches the case's `analyticDecayRate`.
    """
    k = float(params["k"])
    nu = float(params["nu"])
    uMag = float(params["uMag"])
    kTgv = k / 2.0
    phase = np.pi / 2.0 if int(k) % 2 == 0 else 0.0
    decay = torch.exp(torch.tensor(-2.0 * nu * kTgv ** 2 * t,
                                   dtype=positions.dtype, device=positions.device))
    x = positions[:, 0]
    y = positions[:, 1]
    u = uMag * decay * torch.cos(kTgv * x + phase) * torch.sin(kTgv * y + phase)
    v = -uMag * decay * torch.sin(kTgv * x + phase) * torch.cos(kTgv * y + phase)
    return torch.stack([u, v], dim=-1)


def linearWave_analytic(positions: torch.Tensor, t: float,
                        params: dict) -> torch.Tensor:
    """1D linear acoustic wave analytic velocity at time `t`.

    The case (`cases/linearWave.py` / `caseUtils/.../linearWave/wave.py`) seeds
    a small-amplitude sinusoid `delta = A sin(2 pi x / lamda)` and sets the
    linearized velocity `v = c_s * delta`. For a right-travelling acoustic wave
    the density perturbation advects at `c_s`, and the linearized relation is
    `v = (c_s / rho0) * delta`. With the case defaults (rho0 = 1, c_s = 1) this
    is just `A sin(2 pi (x - c_s t) / lamda)`; the general form is kept so the
    metric stays correct if the params are overridden.
    """
    A = float(params["A"])
    lamda = float(params["lamda"])
    c_s = float(params["c_s"])
    rho0 = float(params["rho0"])
    x = positions[:, 0]
    v = (c_s / rho0) * A * torch.sin(2.0 * np.pi * (x - c_s * t) / lamda)
    return v.view(-1, 1)


def sod_exact_density(positions: torch.Tensor, t: float,
                      params: dict) -> torch.Tensor:
    """Exact Riemann-solution density for the frontend Sod case at time `t`.

    Geometry (`caseUtils/compressible/sod/sod.py`): a periodic [-1, 1] box,
    left state on |x| < 0.5, right state outside, i.e. two mirror-image
    shock tubes with interfaces at x = +-0.5. By symmetry the density at x is
    the single-tube solution at |x| with the interface at 0.5 -- the same
    `solve(..., geometry=(0, 1, 0.5))` the case's own plot overlays. Valid
    while no wave reaches x = 0 or |x| = 1 (t_star = 0.15 is well inside).
    The solution is tabulated on a fine grid (2e5 points, spacing 5e-6 --
    ~250x finer than the finest ladder dx) and linearly interpolated.
    """
    from warpSPH.caseUtils.compressible.sod.sodSolution import solve
    left = (float(params["left_pressure"]), float(params["left_rho"]),
            float(params["left_velocity"]))
    right = (float(params["right_pressure"]), float(params["right_rho"]),
             float(params["right_velocity"]))
    _, _, values = solve(left_state=left, right_state=right,
                         geometry=(0.0, 1.0, 0.5), t=float(t),
                         gamma=float(params["gamma"]), npts=200001)
    x = positions[:, 0].detach().abs().cpu().numpy()
    rho = np.interp(x, values["x"], values["rho"])
    return torch.as_tensor(rho, dtype=positions.dtype, device=positions.device)


def gresho_exact_velocity(positions: torch.Tensor, t: float,
                          params: dict) -> torch.Tensor:
    """Exact Gresho-Chan velocity: the vortex is a *steady* solution of the
    Euler equations, so the exact field at any t is the initial azimuthal
    profile (`caseUtils/compressible/greshoVortex/sample.py`) evaluated at
    the particle's current position: v_phi = 5r (r < 0.2), 2 - 5r
    (0.2 <= r < 0.4), 0 outside; centred at the origin of the periodic unit
    box. The standard Gresho metric (Springel 2010, Frontiere 2017) is the
    L1 error of this profile. Particles with r >= 0.4 have zero exact
    velocity, so periodic wrap-around of the (almost) static outer particles
    cannot misplace a moving target."""
    x = positions.detach()
    r = torch.linalg.norm(x, dim=-1)
    vphi = torch.where(r < 0.2, 5.0 * r,
                       torch.where(r < 0.4, 2.0 - 5.0 * r,
                                   torch.zeros_like(r)))
    safe = torch.where(r > 0, r, torch.ones_like(r))
    v = torch.stack([-vphi * x[:, 1] / safe, vphi * x[:, 0] / safe], dim=-1)
    return v


def sedov_exact_density(positions: torch.Tensor, t: float,
                        params: dict) -> torch.Tensor:
    """Exact self-similar Sedov-Taylor density (1D planar) at time `t`, from
    the frontend's `SedovSolution` (the same solve the case uses for its
    stopping rule). The blast is centred at the origin of the periodic
    [-1, 1] box; outside the shock the density is rho0."""
    from warpSPH.caseUtils.compressible.sedov.sedovSolution import (
        SedovSolution)
    sol = SedovSolution(nDim=1, gamma=float(params["gamma"]),
                        rho0=float(params["rho0"]), E0=float(params["E0"]))
    r = positions[:, 0].detach().cpu().numpy().tolist()
    _, _, _, rho, _, _, _ = sol.solution(float(t), r)
    return torch.as_tensor(np.asarray(rho), dtype=positions.dtype,
                           device=positions.device)


# ---------------------------------------------------------------------------
# registry (full t_star + 4-resolution ladders; the 2D incompressible cases
# cost ~nx^3 under adaptive dt, so the overnight full run is ~3-4 h)
# ---------------------------------------------------------------------------

CASES: dict[str, PDECase] = {
    "tgv": PDECase(
        name="tgv", module="warpSPH.cases.periodic.tgv", case_attr="tgvCase",
        ke_nonincreasing=True,
        dim=2, metric="analytic",
        nx_ladder=[32, 48, 64, 96], t_star=2.0,
        analytic=tgv_analytic_velocity, field="velocities",
        notes="primary order-of-convergence benchmark (smooth, exact solution)",
    ),
    "tgv-wc": PDECase(
        name="tgv-wc", module="warpSPH.cases.periodic.tgvWeaklyCompressible",
        case_attr="tgvWeaklyCompressibleCase",
        ke_nonincreasing=True,
        dim=2, metric="analytic",
        nx_ladder=[32, 48, 64, 96], t_star=2.0,
        analytic=tgv_analytic_velocity, field="velocities",
        # The shared frontend default shift is 1/8 of Sun 2017 Eq. (7),
        # weakened for free-surface cases; on TGV that is too weak to improve
        # on plain delta-SPH (it "sits on top of" it). The real delta+ is the
        # full-strength shift, so this leg runs sun2017DeltaSPH
        # (research TGV_NOTES.md section 6: -30% velocity error, 4.5x less volume
        # drift, same cost).
        scheme="sun2017DeltaSPH",
        # Relax the build-time shuffle at the reference (1/8) shift strength
        # so the IC is comparable across schemes: the full-strength
        # relaxation over-mixes the lattice (a2-rms 0.34 at t=0 vs 8.5e-3
        # for the reference glass), which dominated the coarse-resolution
        # ladder rows (TGV_NOTES.md section 7.3). In-run shifting is
        # unaffected (full strength, via `scheme`).
        params={"shuffleEq7": False},
        notes="See the TGV research notes in higherOrderSPH/README.md. "
              "delta+-SPH leg of the TGV vortex, full-strength Sun 2017 "
              "Eq.(7) shifting in-run (see `scheme`); build-time shuffle "
              "relaxation held at the reference strength (`params`); same "
              "IC/analytic as tgv; explicit WCSPH so each step is far "
              "cheaper than the incompressible leg; needs the frontend "
              "densityDiffusion eager-scalar coercion for float64 "
              "(TGV_NOTES.md section 4)",
    ),
    "linearWave": PDECase(
        name="linearWave", module="warpSPH.cases.compressible.linearWave",
        case_attr="linearWaveCase",
        dim=1, metric="analytic",
        nx_ladder=[100, 200, 400, 800], t_star=1.0,
        analytic=linearWave_analytic, field="velocities",
        notes="1D linear acoustic wave (smooth, exact solution)",
    ),
    "gresho": PDECase(
        name="gresho", module="warpSPH.cases.compressible.greshoVortex",
        case_attr="greshoVortexCase",
        ke_nonincreasing=True,
        dim=2, metric="reference",
        nx_ladder=[32, 48, 64, 96], t_star=3.0,
        field="velocities", exact=gresho_exact_velocity,
        notes="steady Gresho-Chan vortex: the exact solution is the initial "
              "v_phi(r) profile at all t (`exact`, the standard Gresho "
              "metric); the finest-ladder reference metric is kept as a "
              "secondary column",
    ),
    "kelvinHelmholtz": PDECase(
        name="kelvinHelmholtz", module="warpSPH.cases.compressible.kelvinHelmholtz",
        case_attr="kelvinHelmholtzCase",
        dim=2, metric="reference",
        nx_ladder=[32, 48, 64, 96], t_star=4.0,
        field="velocities",
        notes="billow roll-up; vs finest-ladder reference",
    ),
    "sod": PDECase(
        name="sod", module="warpSPH.cases.compressible.sod", case_attr="sodCase",
        dim=1, metric="reference",
        nx_ladder=[200, 400, 800, 1600], t_star=0.15,
        field="densities", exact=sod_exact_density,
        notes="shock tube; vs the exact Riemann solution (`exact`): L1 0.98, "
              "L2 0.53 (r^2 >= 0.999) -- textbook first-order shock "
              "capturing. The reference-metric orders (L2 1.31, L1 1.46, "
              "aligned L2 0.99) are inflated by the finite reference; shock "
              "position stable to ~0.1 dx (sub-cell shifts)",
    ),
    "sedov": PDECase(
        name="sedov", module="warpSPH.cases.compressible.sedov", case_attr="sedovCase",
        dim=1, metric="reference",
        nx_ladder=[200, 400, 800, 1600], t_star=1.0,
        field="densities", exact=sedov_exact_density,
        notes="blast wave; the error is a width-mismatch spike at the shock "
              "(coarse peak lower/wider, no overshoot) and the shock is "
              "positioned correctly (sub-cell, sign-convergent shifts) -- "
              "the raw common-cells L2 (order 0.47, non-monotonic) is a "
              "sampling artifact (it evaluates only where the coarse "
              "particles sit: the compressed shell = the error spike); the "
              "full-grid L2 is monotonic (order 0.75) and the L1 area norm "
              "(order 0.92) is the robust reference-metric shock metric; vs "
              "the exact self-similar solution (`exact`): L1 1.03, L2 0.59 "
              "(pre-CRK-fix run); see the Sedov research notes in higherOrderSPH/README.md.",
    ),
}


# Matched-scheme legs (2026-09-26). The registry above runs each case's
# frontend default scheme, which made the Pass-2 table a per-case mix
# (Gresho / KH / linearWave / Sedov default to CRKSPH, Sod to CompSPH). These
# legs run the same case, ladder, metric and IC under the *other* scheme, so
# every comparison is like-for-like: `<case>-std` = standard compressible SPH
# (CompSPH) on the four CRKSPH-default cases, `sod-crk` = CRKSPH on Sod.
_STD_NOTE = ("standard-SPH (CompSPH) leg of `{0}` -- same case / ladder / "
             "metric / IC, scheme swapped; the Phase 1 counterpart of the "
             "CRKSPH default")
for _base in ("linearWave", "gresho", "kelvinHelmholtz", "sedov"):
    CASES[f"{_base}-std"] = replace(
        CASES[_base], name=f"{_base}-std", scheme="CompSPH",
        notes=_STD_NOTE.format(_base))
CASES["sod-crk"] = replace(
    CASES["sod"], name="sod-crk", scheme="CRKSPH",
    # CRKSPH's compatible energy update needs symmetric pair interactions:
    # under Sod's default supportMode='Gather' it drifts total energy by
    # -7.3e-6 at nx=200 (vs +2.5e-16 with KernelMeanSymmetric, the support
    # mode every CRKSPH-default case uses; CompSPH is exact under both).
    spec={"supportMode": "KernelMeanSymmetric"},
    notes="CRKSPH leg of `sod` -- same case / ladder / metric / IC, scheme "
          "swapped (+ the symmetric support CRKSPH's energy conservation "
          "needs); the Phase 2 counterpart of the CompSPH default")
del _base


def load_case_entry(entry: PDECase):
    """Import the case module and return the registered Case object."""
    import importlib
    module = importlib.import_module(entry.module)
    return getattr(module, entry.case_attr)
