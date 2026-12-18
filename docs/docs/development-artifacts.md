# Development records and generated results

User-facing documentation, small regression fixtures, reproduction scripts and
curated guide figures stay in Git. Development logs, detailed qualification
reports, raw measurements and historical plot collections live outside the
checkout. Building these docs and running ordinary tests does not require
the development archive.

## Research sources

The core checkout contains maintained library code, focused regression tests,
reusable documented benchmarks/diagnostics and public documentation. Exploratory
kernels, one-off troubleshooting scripts, campaign coordinators and parameter
sweeps start outside this checkout. Disposable work belongs in `/tmp`; retained
research source is tracked in a separate Git repository.

The local native research repository is:

```text
$WARPSPH_DEVELOPMENT_ROOT/core/research/native-backend/
```

Here the shared root is `/home/lu26029/dev/warpSPHDevelopment`. That workspace is
not itself a Git repository; only the research child has independent source
history. No remote or automatic backup has been configured. Simulation output,
measurements and profiler captures stay outside both source repositories, under
`core/experiments/<study>/<run>/` in the shared workspace.

The 2026-11-03 migration preserves all 102 tracked experiment files from core
commit `58a1062` in `core/archives/research-migration-20261103/`. Its manifest
records original paths, sizes and SHA-256 checksums verified before removal.
The initial research commit is `0892905`. One hundred source/input files are
tracked in the research repository; the two
generated inventory/measurement JSON files remain in the immutable archive.
The manually reviewed operator assessments remain with the research source.
Existing measured-run archives were not modified.

Historical report commands and research README files describe their original
layout and source revision. For exact replay, use the pinned revision/runtime
in a disposable checkout. New research should explicitly select its target core
checkout and output directory; do not restore experiments into the maintained
core checkout to satisfy old relative-path assumptions.

Before promoting a research result, extract the maintained implementation and
minimal regression or a reusable documented tool. Leave the exploratory variants,
raw evidence and campaign scripts in the research/evidence workspace. Record both
source commits, configuration and runtime with important results. Preserve
failed controls alongside passing runs; do not overwrite prior evidence.

`AGENTS.md` applies this rule to agent work. `.gitignore` discourages local run
directories, and `python scripts/check_repository_layout.py` checks the Git index
in CI without loading Torch/Warp. The guard checks notebook contents in the
index and rejects tracked experiment paths, generated builds, logs and
simulation/profiler files. Maintained fixtures have explicit exceptions.
It is a layout check, not a substitute for reviewing whether a new script has a
maintained consumer. Tests, builds and public examples need no research checkout.

### December 2026 transfers

The operator, Krylov, and neighbor benchmark studies moved to
`experiments/core-benchmarks/` in the native research repository. The
Dehnen–Aly replication, additional reconstruction and convergence campaigns,
and PDE case notes moved to `experiments/higher-order-sph/`.
The reviewed transfer is on the local branch `codex/core-reduction-20261218`
at research revision `6c79d570ddab74d72cded2f1371f6353a9953346`. Both directories
have replay instructions for selecting Core source and external results.

The original Core paths are preserved at Core revision
`febf48a1f3073458a122512c1efb4fbf58bd1ae2`. The transfer archive at
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/repository-cleanup/20261218-reduction-r1/`
contains the byte-preserved files under `originals/` and their checksums in
`files.sha256`.

Select the reviewed research revision in a detached local worktree to leave
the active research checkout on its current branch.

```bash
export WARPSPH_DEVELOPMENT_ROOT=/path/to/warpSPHDevelopment
RESEARCH_REPO="$WARPSPH_DEVELOPMENT_ROOT/core/research/native-backend"
REPLAY_ROOT="$(mktemp -d /tmp/warpsph-replay.XXXXXXXX)"
RESEARCH_CHECKOUT="$REPLAY_ROOT/native-backend"
git -C "$RESEARCH_REPO" worktree add --detach "$RESEARCH_CHECKOUT" 6c79d570ddab74d72cded2f1371f6353a9953346
```

For an independent clone, use `git clone --no-hardlinks "$RESEARCH_REPO"
"$RESEARCH_CHECKOUT"` from the same variable setup, then run
`git -C "$RESEARCH_CHECKOUT" checkout --detach 6c79d570ddab74d72cded2f1371f6353a9953346`.

### Dense forward-mode references

The five independent dense assembly probes from the paths below now use
the same filenames under `experiments/forward-mode-references/` at the
research revision above. Its README gives CPU FP64 replay commands with
explicit Core source and `scripts/gradcheck/` paths.

- `scripts/spikes/spike_forward_mode_tier2_density.py` — Density and Interpolate.
- `scripts/spikes/spike_forward_mode_tier2_gradient.py` — Gradient, Divergence, Curl and Brookshaw Laplacian.
- `scripts/spikes/spike_forward_mode_tier2_crk.py` — CRK volume, moments, factors and corrected Gradient.
- `scripts/spikes/spike_forward_mode_tier2_renorm.py` — Renormalization covariance and inverse.
- `scripts/spikes/spike_forward_mode_tier2_renorm_gradient.py` — Renormalization-corrected Gradient.

Retrieve any original by using its path in the pinned Git snapshot.

```sh
git show 656b1147123b0d0a594017e3dd2897795af4d40d:scripts/spikes/spike_forward_mode_tier2_crk.py
```

The six selected forward-mode subprocess canaries still run from the Core checkout.

## Local archive

### Historical regression reports

The [published report tree at Core `74035f2`](https://github.com/wi-re/warpSPHCore/tree/74035f236057a45b68d1615789e53dc6e12ed695/docs/regression)
contains the call-overhead and host-readback audits, October operator and native
performance studies, November frontend comparisons and source-integration
checkpoints, and the original notebook-to-test matrix. The active native
contract and qualification notes remain under `docs/regression/`.

Use Core `7dc4a2d` for the latest replay notes. That revision includes the
updated research paths for the operator evaluation, scaling, register and
native optimization studies, the source pins for the 0.7.1 and stage-attribution
runs, and the Step H diagnostic paths. Read the files directly from a local
clone that contains the revision.

```sh
git ls-tree --name-only 7dc4a2d0c61c043080a3a5b7530c34f5a2224711 docs/regression/
git show 7dc4a2d0c61c043080a3a5b7530c34f5a2224711:docs/regression/native_frontend_stages_2026_11_03.md
```

The revision above selects the report text. Use the study's recorded source
pins and runtime to reproduce the measurements.

### Directory layout

The default layout is a sibling of the source repository:

```text
dev/
  warpSPHCore/
  warpSPHDevelopment/
    README.md
    core/
      README.md
      REPOSITORY_PLAN.md       # detailed plan at the time of migration
      docs/development/        # reports and generated figures
      docs/regression/         # raw results and workload fixtures
      research/native-backend/ # independent Git repo for exploratory source
      archives/               # immutable migration snapshots
      experiments/            # experiment results and reports
      higherOrderSPH/          # generated harness reports
      logs/2026-10-16/          # captured development runs
      manifests/              # migration inventory and SHA-256 checksums
```

Other projects can use separate children such as `plotting/` under the same
`warpSPHDevelopment` root. Backup of that shared folder is manual; no cloud
upload, synchronization or retention service is configured by this repository.

`scripts/development_paths.py` resolves the core artifact directory. To use a
different location, set the shared root (not its `core` child):

```bash
export WARPSPH_DEVELOPMENT_ROOT=/path/to/warpSPHDevelopment
```

This is also useful for worktrees whose immediate parent is not `dev/`.
The helper only resolves paths. Producers create directories when writing;
imports and `--help` do not create an archive.

## Regeneration

Run commands from the source checkout, with the appropriate package/runtime
installed. Set output paths explicitly for tools requiring them:

```bash
export WARPSPH_DEVELOPMENT_ROOT="$(cd .. && pwd)/warpSPHDevelopment"
CORE_DEV="$WARPSPH_DEVELOPMENT_ROOT/core"

python scripts/diagnostics/qualify_mfm.py --suite wave --n 32 --device cpu \
  --precision float64 --backend warp --modes MFM MFV --closures project \
  --tend 0.001 --output "$CORE_DEV/docs/regression/mfm-short-new.json"

python scripts/diagnostics/qualify_reconstruction.py --help
python scripts/diagnostics/qualify_mfm_geometry.py --help
```

`scripts/benchmarks/plot_work_scaling.py` regenerates the October 2026 scaling
figures from archived samples. For a replay, choose fresh paths for both
`--output-dir` and `--manifest`. The transferred neighbor plots also use its
shared rendering helpers and record the helper's source hash.

Development plotting/frontend tools with default result paths now use the
external core directory. Explicit CLI output arguments remain caller-owned.
Historical commands in archived reports preserve the paths used for their
original runs; replace those output paths with the external location when
rerunning them. Source hashes, configurations and numerical assumptions remain
in the original records. Exact historical numbers require compatible sources
and dependencies; regeneration on a newer revision creates new evidence.
Source-hash guards are retained rather than silently relabeling old results.

The recorded linalg survey and upstream Warp CG census remain available at
Core `656b114` in `scripts/diagnostics/audit_linalg_contracts.py` and
`scripts/diagnostics/audit_warp_cg.py`. Use a disposable checkout of that
revision for the historical commands, including the upstream zero-budget and
negative-identity observations. Current solver and upstream comparison
contracts, including independent residual checks, are exercised by
`tests/warp/linalg/`.

The [field reconstruction guide](field-reconstruction-guide.md) is a curated
documentation artifact. Its small figures and example dataset intentionally
remain in `docs/docs/assets/reconstruction/`, and its regeneration command
continues to update those public assets.

## Frontend workload review

The full-step driver and comparison, stage recorder and its test, and the
frontend search benchmark, analyzer, and source resolver are pending review
in the frontend cleanup. The seven candidates from solver snapshot
`dcc202e37ab784338e2c9154e2ed1dddbbe52abd` are kept at
`$WARPSPH_DEVELOPMENT_ROOT/core/archives/frontend-ownership-review/`.
Ordinary Core tests, builds, and documentation remain independent of that
folder and the solver snapshot.

The legacy readback census, workload profiler, wave lane tools, simulation
renderers, and original Core search scripts are preserved in Git at
Core `6573d52`.

The October 2026 TC10 sloshing campaign is historical. Its recorded wall
and ghost geometry fails the current solver's `ghostOffsets` check before
any accepted step. Keep the original fixtures and source hashes for exact
historical replay. The current sloshing case remains available in the solver
as `python -m warpSPH.cases.freeSurface.sloshingTank`.

## Core capability qualification

The bounded core pass is recorded by source commit `2034a4e`. Its final local
checks passed:

| Gate | Result |
|---|---|
| Full CPU suite | 2,568 passed, 2,429 skipped; includes 44 isolated float64 derivative scripts |
| Real-CUDA gate, float32 | 4,143 passed, 163 skipped |
| Real-CUDA gate, float64 | 4,163 passed, 143 skipped |
| Targeted operation matrices | All five passed, including 1D, 2D/both precisions/light jitter and 3D CUDA |
| Public examples | Fourteen configurations per precision on CPU/CUDA |
| Isolated wheel | Same public examples passed on both devices and precisions |
| Documentation | Production build passed |

The runtime was Python 3.13.14, Torch 2.13.0+cu130, Warp 1.17.0 and NumPy
2.5.2, with an RTX PRO 6000 Blackwell for CUDA. Python >=3.10 is the package
metadata range; hosted CPU CI is configured for Python 3.12. Those declarations
do not certify every dependency/OS/GPU combination. Skips and exclusions are
described in the archived reports. Hosted CUDA CI still requires GPU infrastructure.

Detailed evidence is in `core/docs/development/delivery-validation.md` and
`core/docs/regression/capability-delivery-2026-10-16.json` inside the shared
development folder. Historical reconstruction/MFM reports and raw ladders are
there too. The public [reconstruction](reconstruction.md), [MFM/MFV](mfm.md),
[autodiff](autograd.md) and [linalg](linalg.md) pages retain their supported
contracts and explicit limitations. The [runnable examples](examples.md) are
independent of the archive.
