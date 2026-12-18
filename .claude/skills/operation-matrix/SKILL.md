---
name: operation-matrix
description: Run the forward-value diagnostic for warpSPHCore's Warp operators across scheme, neighbor traversal and correction choices.
---

# Checking forward operator values

From the Core checkout with the `warp` extra installed, use the small CPU
matrix after changing a Warp operator. Select the Warp backend and operators
if the environment normally selects native execution.

```bash
WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp \
  bash scripts/diagnostics/run_operation_matrix_sweep.sh --quick
```

The matrix compares against analytic values on a lattice. It tests
applicable operator and scheme combinations using a prepared adjacency list
or grid dispatch, with base, CRK or renormalized corrections. The reported
mean absolute error uses interior particles to avoid the periodic boundary
of the linear reference field. With `--ci`, high error, nonfinite results
or execution failures produce a nonzero exit status.

To isolate a precision, dimension or particle configuration, call the driver
directly. One invocation selects one precision before importing Core.

```bash
python scripts/diagnostics/operation_matrix.py --device cpu --precision float64 --nx 24 --ci --verbose
python scripts/diagnostics/operation_matrix.py --help
```

The [Warp CI workflow](../../../.github/workflows/tests.yml) selects four CPU
matrices, including FP64, 1D and lightly jittered cases. The local wrapper's
`--full` option exercises more configurations and uses CUDA for its 3D runs
when available. Reserve it for changes that affect shared kernel or traversal
logic. Its final `--jitter 0.3` pass reports heavier-disorder errors for
inspection without gating on them.

Use the [gradcheck commands](../gradcheck/SKILL.md) to verify derivatives.
