---
name: gradcheck
description: Run warpSPHCore's torch.autograd.gradcheck regression scripts against the SPH operators (Density, Interpolate, Gradient, Divergence, Curl, Laplacian) -- all of them at once, or a single one while iterating on that operator's kernel or the AD bridge. Use whenever rewriting operator kernels, wp_autograd.py, or anything touching backward-mode differentiation, to catch silently-wrong gradients (adjoint bugs, ternary array-read zeroing, reentrancy/caching bugs) that forward-only checks (see the operation-matrix skill) cannot see.
---

# Running the gradcheck scripts

Six operators, six scripts, all under `scripts/`, all calling
`torch.autograd.gradcheck` directly against `warpOperation` with no manual
Jacobian and no workarounds -- if one of these fails, that's a real AD-bridge
or kernel-adjoint bug, not a flaky check. Every one of these bugs found so
far (reentrancy in `wp_autograd.py`, a silently-zeroed adjoint from a
ternary array read in Interpolate, a `float`-literal type-promotion compile
failure and an out-of-bounds `Dot`-scheme read in Laplacian) was invisible
to `scripts/diagnostics/operation_matrix.py`'s forward-only checks -- see
`warpier_core.md`'s "Backward-Mode (Reverse AD) Findings" and "Gradcheck
Script Rollout Plan" for the full history.

```
scripts/gradcheck/gradcheck_density.py             # legacy manual-Jacobian version, kept for extra coverage
scripts/gradcheck/gradcheck_density_native.py
scripts/gradcheck/gradcheck_interpolate_native.py
scripts/gradcheck/gradcheck_gradient_native.py
scripts/gradcheck/gradcheck_divergence_native.py
scripts/gradcheck/gradcheck_curl_native.py
scripts/gradcheck/gradcheck_laplacian_native.py
```

All of them hardcode `warpSPHCore_PRECISION=float64` (set via
`os.environ.setdefault` before importing `warpSPHCore` -- required, since
Warp bakes precision into every compiled kernel at first import and it
can't change mid-process) and run on `DEVICE = torch.device("cpu")`
(`scripts/gradcheck/_gradcheck_common.py`) -- there's no `--device`/`--precision` flag
to pass, unlike `operation_matrix.py`.

## Run all of them (all ops, ~30-45s)

```bash
pytest tests/operations/test_gradcheck_scripts.py -v
```

This is what CI runs on every push, as part of `pytest tests/`. Each script
runs as its own subprocess (required for the precision-baking reason above,
not a style choice -- see that file's docstring), asserted to exit `0`. Use
this as the default "did I break gradients anywhere" check.

## Run one operator directly (fast iteration loop)

While actively working on a single operator's kernel or its AD path, call
the script directly instead of going through pytest -- you get the full
stdout (per-case breakdown, e.g. self- vs. non-self-particle gradient terms
for Density; a `--plot` option on `gradcheck_density.py`) instead of a
pass/fail assertion:

```bash
python scripts/gradcheck/gradcheck_gradient_native.py
```

Swap in `curl`/`divergence`/`interpolate`/`laplacian`/`density` for the
operator you're touching. Each takes ~5-7s and prints one `PASSED`/`FAILED`
block per case (multiple `GradientScheme`/`LaplacianScheme` variants, field
ranks, and a "shared query==reference tensor" regression guard where
applicable -- see each script's own module docstring for exactly what it
covers).

## Adding a new operator or a new case

Follow the existing pattern rather than writing one from scratch:

1. Import shared fixtures from `scripts/gradcheck/_gradcheck_common.py`
   (`make_domain`, `single_particle_case`, `line_case`, `grid_case_2d`,
   `build_adjacency`) instead of duplicating setup.
2. Call `torch.autograd.gradcheck(f, (positions, supports, masses, ...))`
   directly against `warpOperation` -- no manual Jacobian, no per-call
   cloning (that workaround predates the reentrancy fix and is obsolete).
3. Register the new script's filename in `GRADCHECK_SCRIPTS` in
   `tests/operations/test_gradcheck_scripts.py` so it's picked up by CI
   automatically.

## A gotcha worth knowing before rewriting kernel code

A Python ternary assigned to a local var inside a `@wp.func`
(`fv = a[i] if cond else a[j]`) can compile fine and run the right branch at
runtime, yet silently produce a **zero adjoint** for the array read -- this
is exactly what Stage 2 (Interpolate) found. The explicit `if: ... else:`
block form doesn't have this problem and is what every other operator
already uses. If a gradcheck starts failing right after refactoring a
branch like this into a ternary, check that first.

## Backward reentrancy and reusable cotangents

Run these checks after changing either Warp backward bridge:

```bash
python -m pytest --suite warp --device cpu tests/warp/operations/test_gradcheck_scripts.py -k twice_in_process
python -m pytest --suite warp --device cpu tests/warp/operations/test_backward_seeds.py
```

Use `--device cuda` for the seed check on CUDA. The illustrative
[four-way reentrancy experiment](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/scripts/repro/repro_warp_grad_reentrancy.py)
is preserved at its historical revision.
