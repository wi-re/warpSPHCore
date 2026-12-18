# Convergence harness

The [higher-order study](../README.md) uses this harness for static,
frozen-particle and PDE comparisons. `REPORT.md` and `FINDINGS.md` in the
[frozen records](../README.md#frozen-records) preserve the standard SPH, CRKSPH
and Bonet–Lok comparison baselines. In those FP64 jittered patch tests,
CRK reproduced constant and linear values and linear gradients to roundoff,
including the open-boundary band. Bonet–Lok reproduced linear gradients.
Randles–Libersky value renormalization reproduced constants. At fixed
support-to-spacing ratio the standard interpolation kept its lattice bias,
and the Brookshaw Laplacian pointwise error was dominated by particle-scale
noise. The frozen TGV probe measures the sensitivity to particle disorder
using the retained fixtures. Record a new baseline version if a fixture
or harness rule changes, and rerun the affected comparisons.

Run from the Core checkout root after `pip install -e ".[warp]"`. Plotting
requires Matplotlib. The PDE benchmark and Sod probe require a compatible
`warpSPH` frontend.

Baseline, disorder, frozen, PDE, Sod ripple and full RKPM runs accept an
output directory through `--out`. The default is a fresh run under
`core/experiments/higher-order-sph/` in the
[shared evidence workspace](../../docs/docs/development-artifacts.md).
RKPM smoke writes no report.

## Layout

| File | Role |
|---|---|
| `particle_sets.py` | `build_case`: densest-packing lattices (1D/2D-hex/3D-FCC, jitter, seeded) via the shipped `sampleDensestLattice`, open/periodic domains, interior/boundary masks, densities, adjacency |
| `test_fields.py` | monomials (degree 0–4, scalar + one linear vector field) and smooth fields (commensurate sinusoid modes, wrapped Gaussian), each with analytic value/gradient/Laplacian |
| `operators.py` | the common probe interface over `warpOperation`: modes `standard` / `crk` (CRK apparent volume, per the validated frontend usage) / `renorm` (Bonet–Lok corrected gradient) / `renormVal` (full renorm gradient + Randles–Libersky value renormalization `f̂/S`, derived from two `Interpolate` calls); probes `interpolate` / `gradient` (Difference) / `laplacian` (Brookshaw, scalar) |
| `metrics.py` | masked L1/L2/L∞, log-log order extraction with saturation **and exact-zero** detection (pure numpy/torch) |
| `conditioning.py` | renorm condition numbers from the shipped eigenvalues, identity-fallback row detection (pure torch) |
| `report.py` | standardized CSV / markdown / log-log plot output |
| `run_baseline.py` | sweep driver: suites `patch`, `resolve-open`, `resolve-periodic`, `smoothing`, `conditioning`; writes `results/`, `figures/`, `REPORT.md`; `--smoke` is the CI matrix |

```bash
python higherOrderSPH/harness/run_baseline.py --smoke --device cpu
python higherOrderSPH/harness/run_baseline.py
python higherOrderSPH/harness/run_baseline.py --suites patch,resolve-open --kernels Wendland2 CubicSpline
```

The TGV and Sedov research notes are in the `pde-notes/` directory of the
[research transfer](../README.md). The frozen TGV input files remain
available to the [disorder probe](data/README.md).

## PDE benchmark (`pde/`)

The benchmark measures L2 field error and conservation drift for registered
`warpSPH` cases. The reference is an analytic solution where available or the
finest run projected onto a common grid.

| File | Role |
|---|---|
| `pde/pde_cases.py` | case registry: `PDECase` and analytic fields |
| `pde/conservation.py` | driver-side conserved quantities + drift (pure torch; mass exact, KE relative, momentum/angmom as absolute final norms for the ~0-symmetric ICs) |
| `pde/field_error.py` | the reference metric: cloud-in-cell (CIC) projection of both particle sets onto a common grid, RMS L2 over the shared cells (pure torch; density = mass/cell volume) |
| `pde/run_pde.py` | the driver: float64, per-(case, nx) rows, observed order per case, `REPORT_pde.md` + `results/pde_rows.csv` |

```bash
python higherOrderSPH/harness/pde/run_pde.py --cases sod sedov
python higherOrderSPH/harness/pde/run_pde.py --cases linearWave --smoke --device cuda:0
python higherOrderSPH/harness/pde/run_sod_ripple.py --out /tmp/warpsph-sod
```

Omitting `--cases` runs the full PDE registry. Smoke runs use the lowest
resolution and write separate outputs. Core `8d72e18` preserves the former
standalone commands in `pde/derive_crk_limiter.py` and
`pde/run_crk_limiter_sweep.py`. Their builder hook is gone and frontend
`aa402917` superseded the September settings they compared. The modules
still provide functions used by Core tests and frontend probes.

## High-order reference operators and reconstruction

The PyTorch references support CPU and float64. The RKPM sweep also calls the
Core Warp operators for comparison.

| file | role |
|---|---|
| `rkpm.py` | order-p moment system + local polynomial fit: MLS/RKPM and the LABFM variant `constant=False`; value / gradient / Hessian / Laplacian, `interface_states` |
| `rkpm_modes.py` | registers `rkpm1..3` and `labfm<k>` through `operators.register_mode` |
| `run_rkpm.py` -> `REPORT_rkpm.md` | static suites with RKPM modes, p=1 vs CRK cross-check and conditioning vs order |
| `reconstruct.py` | nine-stencil TENO (Gao 2023) / WENO (Avesani 2014) interface-state reconstruction |

The [research transfer](../README.md) includes runnable LABFM order/stencil
sweeps, high-order frozen-particle evolution, modal probes, MLS/TENO/WENO
interface-state comparisons, and upwind advection with Core's
`Reconstructor`.

## MFM and MFV

The [MFM/MFV guide](../../docs/docs/mfm.md) names the qualifiers, which use
`mfm_driver.py`, the independent `exact_riemann.py` solution, and Gresho
helpers. The `run_mfm_{sod,smooth,gresho}.py` drivers provide reference cases
for frontend G1/D4 checks. G1 locates its imports in a Core source checkout
or through `WARPSPHCORE_HARNESS`.

Campaign drivers include the CUDA timing `bench_mfm_backends.py` and
`gizmo_gresho.py` / `gizmo_wave.py`. The latter require a GIZMO scratch build
with MPI, HDF5 and GSL. Their source specifies build flags, matching and
metrics.

## Automated checks

The Warp suite exercises baseline, RKPM and reconstruction checks in
`tests/warp/convergence/`. The frozen/disorder smoke checks and the PDE
`linearWave` smoke check are GPU-marked. The latter also needs the frontend.
MFM operator contracts are covered in
`tests/warp/operations/test_mfm*.py`.

## Conventions

- float64 (`warpSPHCore_PRECISION=float64`, set by the driver before
  import); Wendland2 default kernel; jitter 0.3; default target
  neighbors 40 (h/Δx ≈ 3.6 in 2D).
- Monomial patch tests run on the **open** domain (a linear field is not
  periodic, so the Difference gradient is seam-contaminated on periodic
  domains); the periodic resolution sweep uses periodic smooth fields.
- Keep generated results and figures in the shared evidence workspace.
