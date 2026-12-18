# Higher-order SPH

- [Convergence harness](harness/README.md) covers static operator accuracy,
  reference reconstruction, PDE comparisons and maintained checks. Its
  frozen SPH, CRKSPH and Bonet–Lok baselines remain comparison points.
- The Dehnen & Aly 2012 replication covers kernel identity, density and
  linear stability. Core retains the [density-correction design note](dehnen2012_convergence-without-pairing-instability/renorm_eps_design_note.md)
  and the paper values used by the kernel audit. Pairing relaxation, 3D Gresho
  and Sod, and relative step cost remain open.

The replication, six reconstruction campaign drivers, and TGV and Sedov
study notes are in the local research Git repository
`$WARPSPH_DEVELOPMENT_ROOT/core/research/native-backend` at
`cb6a57f9a91a6d7291037fead1fb5f2d65196a4a:experiments/higher-order-sph`. Follow that directory's
`README.md` to select the Core checkout and an external run directory.

The [reconstruction documentation](../docs/docs/reconstruction.md) covers the
production MLS/LABFM and TENO/WENO paths and their derivative contracts. Core
qualification includes cubic MLS/LABFM frozen advection. The maintained
[MFM/MFV documentation](../docs/docs/mfm.md) covers the Core kernels, and the
frontend has a registered meshless step. The
[harness reference stepper and MFM/MFV diagnostics](harness/README.md#mfm-and-mfv)
provide independent qualification and frontend port-fidelity references.

Remaining research includes matched frozen diffusion and full-scheme
comparisons, LABFM boundary/disorder and hyperviscosity behavior, reconstruction
inside Riemann-SPH stages, and MFM/MFV face consistency and disorder. Keep
matched inputs, reference methods and evidence with each comparison. The
former study plan is available at `dcb14a7:higher_order.md`.

Use the installed kernels and the [kernel audit](../scripts/kernels/README.md)
when checking a reference paper. Record discrepancies and the exact source
revision before changing kernel data. Save new results under the shared
[development workspace](../docs/docs/development-artifacts.md).

## Frozen records

The original Dehnen–Aly report and phase 5 stability log, plus the convergence
harness reports and findings, are preserved by original Core path under
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/repository-cleanup/20261218-reduction-r1/originals/`.
They can also be read from the pre-transfer Core revision. For example, from
a Core checkout that contains that revision:

```bash
git show febf48a1f3073458a122512c1efb4fbf58bd1ae2:higherOrderSPH/dehnen2012_convergence-without-pairing-instability/REPORT.md
git show febf48a1f3073458a122512c1efb4fbf58bd1ae2:higherOrderSPH/harness/FINDINGS.md
```

The static Dehnen–Aly results cover the kernel, Fourier, density and linear
stability checks. The historical cubic long-wave discrepancy came from a
phase reference using raw wrapped coordinates. The phase 5 log records the
correction. Use the [convergence harness](harness/README.md) for maintained
comparisons and the research launcher for new campaign runs.
