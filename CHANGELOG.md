# Changelog

## 0.8.2 — 2026-12-27

- Let Warp MFM and MFV solvers complete raw kernel sums, second moments,
  and neighbor counts before Core computes volumes, moment inverses, and rank
  diagnostics. The reflected wall solver in warpSPH uses this extension to
  add contributions from reflected gas. [Moment completion API](docs/docs/mfm.md#geometry-gradients-and-faces)

## 0.8.1 — 2026-12-20

- Restore imports on Python 3.10 and 3.11 by fixing the call audit report
  header. CI now compiles the package on Python 3.10.
- Exercise CG residual replacement with a reproducible FP32 cancellation
  case across Torch and BLAS versions. Solver behavior is unchanged.

## 0.8.0 — 2026-12-20

Coordinated release with warpSPH, warpSPHIntegrators and warpSPHPlotting 0.8.0.

- Add an experimental native CPU/CUDA backend with opt-in selection. It covers
  compact and owned-row search, core SPH and corrected operators, native Verlet,
  renormalization, linear algebra, polynomial reconstruction and meshless
  operators. See the [native backend guide](docs/docs/native-backend.md) for
  qualified first-order derivatives and experimental HIP compilation. Warp
  remains the default backend and is installed with the `warp` extra.
- Provide source wheels with cached native JIT builds, platform-specific native
  wheels, and a standalone C++ build. Pin binary wheel dependencies to the
  installed Torch distribution and check the exact runtime identity on load.
  CI installs and checks both wheel types built from one source distribution.
- Support opt-in native operators inside the Warp frontend, including CRK and
  owned-row execution. The frontend retains its Warp runtime and existing
  particle ordering.
- Infer spatial dimension from operation inputs. Remove the `warpSPHCore_DIM`
  setting and `warpSPHCore_config.dim` attribute. The `dim` keyword in
  `warpSPHCore_config.configure()` is still accepted and ignored.
- Wrap signed int32 periodic cell indices with an exact integer remainder,
  independent of the configured floating-point precision.
- Correct Warp 3D support-volume conversion, preserve independent storage for
  Warp backward seeds, and improve relative CRK rank selection and native
  near-origin value pullbacks. Validate meshless rate gamma and reconstruction
  order at the public boundary.
- Move campaign sources and records to the research and evidence workspaces.
  Retain independent numerical references, fixtures and public examples with
  their Core tests. See [development records](docs/docs/development-artifacts.md).

## 0.7.1 — 2026-11-03

Coordinated GitHub checkpoint with warpSPH and warpSPHIntegrators 0.7.1.

- Add explicit eager whole-row CSR chunk storage with owned J/pair work,
  replicated particle fields, Gloo/NCCL transport and coordinated rebuilds.
- Preserve deterministic row identity, native search-history reconstruction,
  empty owners, rank/partition changes and allocation-failure propagation.
- Declare query/reference roles in prepared operators and port the admitted
  operators and meshless exchanges without global pair-buffer fallbacks.
- Retain ordinary flat search/operator defaults and existing AD/graph contracts.

The separate native C++ backend branch is excluded from this checkpoint.
Chunked AD/graphs and configurations outside the documented eager support matrix
remain unsupported. See the [owned-row integration record](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/regression/multigpu_source_integration_2026_11_03.md)
for qualification.
