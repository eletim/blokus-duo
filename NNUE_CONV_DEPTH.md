# NNUE convolution and depth stage (seq75)

Status: implementation selected; paired cap6/cap48 final games running. Previous CPU_NNUE, NNUE_SPEED, NNUE_FUSED and NNUE_POLICY_NATIVE results remain fixed known material. No training, model replacement, production change or main merge.

## Precommitted finite plan

`artifacts/nnue-conv-depth/plan.json` records the additional 24-hour local ceiling, unchanged selected g5/g0/g5 weights, policy weights, full candidate population, width8 and second-player komi+4. The service has a 23-hour safety ceiling. Development gates: logit max error2e-4, top8 set changes≤1%, order≤2%, chosen move≤2%, fixed-work speed≥1.03×. Final results do not select implementations or relax gates.

Two convolution implementations use zero-padded reusable planar buffers, AVX2, identical float32 multiply/add order and no FMA contraction: eight output-channel lanes, or eight adjacent spatial lanes. Both preserve the two convolution layers, all weights and ReLU. Boundary branches move outside convolution loops. No candidate or search branch is removed.

## New common-condition measurement

This is a new side-by-side experiment, not replay or reconstruction of previous individual benchmarks. New random legal development trajectories, all3seeds, 1,002 nonterminal policy conditions; 60 fixed-depth2 search conditions, one pinned CPU/thread, 5warmup and31 interleaved/reversed repetitions. Raw per-condition median/p95, host/build and all outputs are saved.

| Implementation | Sum of per-condition median search time (ms) | Direct speed vs original Python |
|---|---:|---:|
| original Python |212.488|1.000|
| fast |154.339|1.377|
| fused |73.595|2.887|
| policy-native |45.401|4.680|
| convolution output SIMD |27.245|7.799|
| convolution spatial SIMD (selected) |27.106|7.839|

All60 conditions have identical nodes, root candidate order and chosen move. These direct cumulative measurements must not be replaced by products of past ratios. Spatial SIMD is1.675× the preceding policy-native implementation. Its fixed-work advantage over output SIMD is only0.5%; no universal superiority is claimed. Output SIMD has the faster isolated kernel.

Policy wrapper median on the same set: Torch61.380us, previous native32.840us, output SIMD11.880us, spatial SIMD12.800us. Separately instrumented component medians: previous convolution22.330us, output5.260us, spatial6.300us; kernel totals30.355/10.520/11.865us. Instrumented timings are not used for the full-search speed ratio.

Both convolution variants are bit-identical to preceding policy-native on all1,002 conditions. Relative to the strict Torch reference, inherited rounding remains: max logit error1.526e-5, four full-rank differences, zero top8 order/set differences. It remains an approximate policy relative to Torch, not a newly trained policy. Thirty depth4 conditions plus terminal, input/output isolation, parent preservation and malformed-state checks pass. Rebuilding the selected binary produced identical bytes. Sources/build metadata and host binary are snapshotted; another CPU requires a compatible rebuild, AVX2 and libmvec.

New Python-inclusive evaluator measurements: original refresh19.635us/delta+head8.825us; fast16.490/8.730us; fused1.385/0.840us. Original/fast delta uses a prepared child; fused includes its native transition, so these are explicitly different API boundaries. The previous native-internal0.214us delta+head remains a historical measurement, not a new same-set result. NNUE shape and weights are unchanged.

## Selected implementation and independent depth comparison

`implementation-selection.json` freezes spatial variant1, policy mode3, source/library hashes before final games. Final128 fresh opening groups are checked against prior teacher/evaluation/development states; old evaluations are known material. Both conditions use the same group, model seed, seat and RNG assignment. Each condition has768 games (128×3×2) against frozen g10, always500ms/width8/komi+4. Candidate cap6 versus cap48 is the only setting change; g10 stays cap6. Group-paired win-rate, score-rate and margin differences will be computed after completion. Wins/all includes draws in the denominator; score rate gives draws0.5.

The final table must distinguish nominal cap, completed actual visited depth, evaluation-entry nodes (not unique positions), NPS, action wall time and p95/max overshoot. Cap48 is a separate search-setting diagnosis, not an implementation speed claim. No chess-strength conclusion is available while games run.

## Artifacts and reproduction

New sources `nnue_policy_conv.pyx`, `nnue_conv_kernels.h`, `nnue_conv_adapter.py`; build `scripts/build_nnue_policy_conv.py`. New development/measurement/components/validation/holdout processes have completed and must not be rerun as recovery. `nnue_conv_campaign.py` is one-shot and currently runs as `blokus-nnue-conv-depth.service`; do not restart or change selected files while active.

After computation completes: `nnue_conv_audit.py`, `nnue_conv_summary.py`, then generic archive/verify with ROOT overridden to `artifacts/nnue-conv-depth`, each once. Audit, archive verification, final UI/browser validation and formal report remain pending. PR6 and VPN8766 read-only research page are the delivery scope; g10/main/8765 and human records remain protected.
