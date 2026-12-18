---
name: gradcheck
description: Run warpSPHCore's focused Warp autograd, JVP and kernel derivative checks after changing an SPH operator or the Warp differentiation bridge.
---

# Checking Warp operator derivatives

From the Core checkout with the `dev` extra installed, run the subprocess
checks for the affected operator. The pytest file lists the exact scripts it
runs. It includes reverse-mode gradchecks, forward-mode and HVP checks, and a
raw Warp kernel derivative check. Each script runs in a fresh interpreter with
`warpSPHCore_PRECISION=float64`, since Warp fixes precision at the first Core
import. The shared gradcheck fixtures use CPU tensors.

```bash
python -m pytest --suite warp --device cpu tests/warp/operations/test_gradcheck_scripts.py -k gradcheck_gradient_native
```

For direct diagnostics, run one script in a fresh process and set precision
explicitly. Select the Warp backend and operators if the environment
normally selects native execution.

```bash
WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp warpSPHCore_PRECISION=float64 \
  python scripts/gradcheck/gradcheck_gradient_native.py
```

After changing the backward bridge, also check repeated calls in one process
and reuse of explicit cotangents:

```bash
python -m pytest --suite warp --device cpu tests/warp/operations/test_gradcheck_scripts.py -k twice_in_process
python -m pytest --suite warp --device cpu tests/warp/operations/test_backward_seeds.py
```

The cotangent test also accepts `--device cuda` on a CUDA host. The
subprocess scripts keep their own device selection.

Reuse `scripts/gradcheck/_gradcheck_common.py` for small cases. Freeze
neighbor membership when finite-differencing through the operator. The
`build_adjacency` fixture supplies an adjacency list, while
`build_grid_adjacency` supplies a compact hash grid when the grid traversal
itself needs coverage. Register new scripts in the appropriate list in
`tests/warp/operations/test_gradcheck_scripts.py`.

A passing derivative check covers the selected inputs and traversal. Use
the [operation matrix](../operation-matrix/SKILL.md) for forward values and
[the native backend guide](../../../docs/docs/native-backend.md#correctness-qualification)
for native and cross-backend qualification.
