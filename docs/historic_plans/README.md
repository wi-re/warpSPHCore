# Historical Core architecture plans

Use the [operator wiki](../docs/index.md) and the
[repository plan](../../REPOSITORY_PLAN.md) for current contracts and priorities.
These plans preserve derivations, regressions, and design decisions from the
initial Warp and AD work. The links below use the published snapshot
`74035f236057a45b68d1615789e53dc6e12ed695`. Use the full pre-retirement
snapshot `7dc4a2d0c61c043080a3a5b7530c34f5a2224711` for the exact files,
including later link corrections.

```sh
git show 7dc4a2d0c61c043080a3a5b7530c34f5a2224711:docs/historic_plans/warpier_core.md
```

| Record | Contents |
| --- | --- |
| [`warpier_core.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_core.md) | Structured kernel ABI, unified traversals and the original regression baseline. |
| [`warpier_fields.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_fields.md) | Field view ownership, zero-on-acquire, state bundles, and the Step H workload audit. |
| [`warpier_adjoint.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_adjoint.md) | Geometry JVP derivations, including kernel Laplacian and correction derivatives. |
| [`warpier_forward_mode_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_forward_mode_plan.md) | Wave-equation, implicit shifting, and the proposed incompressible comparison. |
| [`warpier_jvp_dual_argument_pruning_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_jvp_dual_argument_pruning_plan.md) | Dual and inert argument overhead, attempted pruning, and the corrected timing interpretation. |
| [`warpier_tier2_combined_jvp_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_combined_jvp_plan.md) | Combining value and geometry tangents in one call. |
| [`warpier_tier2_correction_jvp_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_correction_jvp_plan.md) | Apparent-volume, CRK and renormalization tangents, including the uniform-grid adjoint repair. |
| [`warpier_tier2_jvp_csr_backend_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_jvp_csr_backend_plan.md) | Migration from pair-indexed reduction to per-query CSR accumulation. |
| [`warpier_tier2_jvp_remaining_work_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_jvp_remaining_work_plan.md) | Disposition of the combined JVP, the waived CSR benchmark, and the chained reverse-mode demonstration. |
| [`warpier_tier2_jvp_reverse_mode_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_jvp_reverse_mode_plan.md) | Tape-backed reverse differentiation through the explicit operator JVPs. |
| [`warpier_tier2_operators_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_tier2_operators_plan.md) | Rollout and scope decisions for the operator geometry JVPs beyond Density. |
| [`warpier_unified_operator_wrapper_plan.md`](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/historic_plans/warpier_unified_operator_wrapper_plan.md) | Automatic JVP dispatch from Torch dual tensors and the nested dual-level probe. |

The solver's `COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md` follows up on Phase 6
of the forward-mode plan. The active [implementation lessons](../lessons_learned.md)
carry forward kernel and bridge maintenance constraints. The published
snapshot also retains the [full lessons log](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/docs/lessons_learned.md)
and [Warp constant-arithmetic reproduction and draft upstream report](https://github.com/wi-re/warpSPHCore/blob/74035f236057a45b68d1615789e53dc6e12ed695/warp_float32_binop_constants.md).
