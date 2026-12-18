"""Case settings and accuracy metrics reused by solver limiter probes.

The original standalone comparison driver and its historical baseline are
available at Core revision `8d72e18`.
"""

from __future__ import annotations

import os
os.environ.setdefault("warpSPHCore_PRECISION", "float64")

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

# case -> spec overrides for the A/B (on top of derive_crk_limiter.CASES),
#         whether KE must be non-increasing (unforced steady / decaying flow)
SWEEP = {
    "sod":             (dict(nx=800, tLimit=0.15), False),
    "sedov":           (dict(nx=400), False),
    "noh":             (dict(nx=200), False),
    "kidder":          (dict(nx=100), False),
    "woodwardColella": (dict(nx=1000), False),
    "linearWave":      (dict(nx=200), False),
    "gresho":          (dict(nx=64, tLimit=3.0), True),
    "yeeVortex":       (dict(tLimit=2.0), True),
    "kelvinHelmholtz": (dict(nx=64, tLimit=2.0), False),
    "hydrostatic":     (dict(nx=64, tLimit=2.0), False),
    "shearingNoh":     (dict(nx=64, tLimit=0.6), False),
    "triplePoint":     (dict(nx=64, tLimit=2.0), False),
    "rayleighTaylor":  (dict(nx=64, tLimit=2.0), False),
    "sod2d":           (dict(nx=100, tLimit=0.15), False),
}


# ---------------------------------------------------------------------------
# case-specific accuracy metrics
# ---------------------------------------------------------------------------

def _vw_l1(field, exact, st):
    from field_error import particle_error_norms
    return particle_error_norms(field, exact, st.masses / st.densities)


def accuracy(name: str, st, t: float, params: dict, res) -> dict:
    """Case-specific error vs a reference, where one exists."""
    import pde_cases as PC
    x = st.positions
    if name == "sod":
        import run_sod_ripple as R
        m, _ = R.ripple_metrics(st, t, params)
        return m
    if name == "sedov":
        n = _vw_l1(st.densities, PC.sedov_exact_density(x, t, params), st)
        return {"l1_rho_exact": n["l1"], "l2_rho_exact": n["l2"]}
    if name == "noh":
        gamma, rho0, vs = (float(params[k]) for k in ("gamma", "rho0", "v_s"))
        rho_s = rho0 * ((gamma + 1) / (gamma - 1)) ** 1
        ex = torch.where(x[:, 0].abs() < vs * t, torch.full_like(x[:, 0], rho_s),
                         torch.full_like(x[:, 0], rho0))
        n = _vw_l1(st.densities, ex, st)
        return {"l1_rho_exact": n["l1"], "l2_rho_exact": n["l2"]}
    if name == "kidder":
        # exact self-similar Kidder solution (frontend caseUtils), evaluated
        # over the interior -- the outer bands are driven from it each step
        from warpSPH.caseUtils.compressible.kidder.bc import kidderDensity
        ctx = res.ctx
        ex = torch.as_tensor(kidderDensity(t, x, ctx.schemeConfig, ctx.scratch["solution"]),
                             dtype=x.dtype, device=x.device).reshape(-1)
        n = _vw_l1(st.densities, ex, st)
        return {"l1_rho_exact": n["l1"], "l2_rho_exact": n["l2"]}
    if name == "linearWave":
        from metrics import error_norms
        ex = PC.linearWave_analytic(x, t, params)
        return {"l2_v_analytic": error_norms(st.velocities, ex)["l2"]}
    if name == "gresho":
        n = _vw_l1(st.velocities, PC.gresho_exact_velocity(x, t, params), st)
        return {"l1_v_exact": n["l1"], "l2_v_exact": n["l2"]}
    if name == "yeeVortex":
        beta, xc, yc = (float(params[k]) for k in ("beta", "xc", "yc"))
        r2 = (x ** 2).sum(-1)
        term = beta / (2 * math.pi) * torch.exp((1 - r2) / 2)
        ex = torch.stack([term * (-(x[:, 1]) + yc), term * (x[:, 0] - xc)], -1)
        # the steady vortex lives in the interior; the buffer rings are driven
        core = r2.sqrt() < 4.0
        n = _vw_l1(st.velocities[core], ex[core], _Sub(st, core))
        return {"l1_v_exact_core": n["l1"], "l2_v_exact_core": n["l2"]}
    if name == "hydrostatic":
        v = st.velocities.norm(dim=-1)
        return {"max_speed": float(v.max()), "rms_speed": float(v.pow(2).mean().sqrt())}
    return {}


class _Sub:
    """Minimal masked view (masses / densities) for particle_error_norms."""
    def __init__(self, st, mask):
        self.masses = st.masses[mask]
        self.densities = st.densities[mask]
