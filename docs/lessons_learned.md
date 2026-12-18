# Lessons learned

These are maintenance checks for Warp kernels, the Torch bridge, and their
validation. The [historical architecture index](historic_plans/README.md)
points to the original investigations and reproductions.

## Warp kernel authoring gotchas

- Use typed scalars in traced arithmetic and at launch boundaries. Python
  scalar launch arguments can infer FP32. A cast around host-literal
  arithmetic inside a Warp kernel can also round the intermediate to FP32.
  Compute FP64 constants at module scope and cast the resulting constant by
  name, or use a full-precision literal. B7's spline knots and
  `volumeToSupport_warp` use module-level constants.
- Return an explicit typed value from every path of a value-returning
  `@wp.func`. Exercise both CPU and CUDA compilation when the function is
  supported on both devices. Pass the tensor's device explicitly to a launch.
- Keep concrete vector widths at the tensor conversion boundary when kernel
  dimensions are inferred. Dimension-generic output arguments use
  `wp.array(dtype=Any)` with a correctly typed Warp view. For rank-one
  coordinate axes, construct canonical strides with `torch.stack(..., dim=1)`.
  Torch can consider a degenerate singleton stride contiguous while Warp still
  rejects it.
- Accumulate differentiated outputs locally and store each output entry
  once. Writing `out[i] += value` can mutate the saved forward output during
  Warp's adjoint replay. For large per-particle arrays, consider one thread
  per output entry instead of a large per-thread vector type.
- Gradcheck changes to traced array reads, runtime loops, and manual
  vector/matrix contractions. Past silent adjoint failures included array
  reads in a ternary, multiplicative updates inside a runtime loop, and a
  loop-accumulated projection reused in a nonlinear expression. Explicit
  branches, straight-line small powers, and moving a reduction into a
  separate returning `@wp.func` addressed those cases. Prefer an already
  checked contraction helper where its indexing matches the formula.
  The [August 21 correction](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/lessons_learned.md#L84-L111)
  records a zero reverse derivative of the primal Gradient with respect to
  `referenceVolumes` on Warp 1.16.0, even when the ternary read different
  arrays in its two branches. Check both same-array and different-array reads.
- At zero separation, check the operator's selected limit. Coincident
  query/reference coordinates can be independent variables with nonzero
  per-role curvature. When both roles share the same particle variable, its
  position sensitivity can cancel. Test both the independent-role limit and
  the shared-variable result. See
  [kernel derivatives](docs/kernels.md) and the
  [Density HVP contract](docs/operations/density.md).

## AD-bridge / autograd gotchas

- Seed the tape through `Tape.backward(grads=...)` using owned, layout-compatible
  storage and the forward output's Warp dtype. A plain 2D scalar array
  and a per-particle vector array can have the same Torch shape.
  A view of the caller's seed can be modified when Warp clears adjoints.
  Clone gradients returned to Torch before clearing the tape.
- Keep independent query/reference adjoint buffers for aliased inputs.
  Otherwise Warp can sum both roles into one buffer and Torch can then
  add that sum twice. Reset a reused gradient buffer on acquisition.
  A previous forward may have had no backward to clear it.
- Keep a differentiable call's kernel arguments valid through its
  backward. Warp can read struct fields during the adjoint replay.
  Reusing and mutating a struct from a later call can corrupt deferred
  backward. The state-bundle reuse gate and its deferred-backward test
  cover this lifetime.
- Check the differentiation boundary whenever a raw `wp.launch` is
  reachable from a differentiable pipeline. The launch needs a tape or
  explicit derivative bridge to propagate gradients to its inputs.

## Testing and CI

- Compare forward values and use `torch.autograd.gradcheck` on the real
  operator. Direct gradcheck exercises retained-graph backward more than
  once. A passing gradcheck checks consistency with the implemented primal
  formula, so separately verify that an adjoint-oriented rewrite preserves
  the intended forward values.
- Sweep supported dimensions, devices, precision, and scheme values for
  affected branches. Verify forwarded mode arguments and unsupported-mode
  guards. Set the process precision before Core import and use a separate
  process for another precision.
- For CRK and renormalization, check their defining reproduction properties
  on disordered particles and truncated support near boundaries. Symmetry
  on a regular interior lattice can hide a transposed moment derivative.
  Use a reference and tolerances appropriate to the stencil and precision.
  For dimension sweeps, choose a support in units of particle spacing and
  convert it with `n_h_to_nH` rather than carrying one target neighbor
  count across all dimensions.
  The operation-matrix CI gate uses jitter 0.01. Calibrate thresholds
  separately when using stronger jitter as a new acceptance gate.
- Exercise eager execution after removing a TorchScript decorator. A
  decorated scalar-math path may accept arguments that the eager Torch
  overload rejects. Test an affected fixture or normal entry point as
  well as import.
- Keep grid traversal and correction regressions in the focused operator
  tests. Keep curated notebooks for explanation and follow the
  [artifact policy](docs/development-artifacts.md) for saved outputs.
