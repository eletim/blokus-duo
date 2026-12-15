# NNUE convolution and depth stage (seq75)

Status: computation and all-game audit complete; final paired results below. Previous CPU_NNUE, NNUE_SPEED, NNUE_FUSED and NNUE_POLICY_NATIVE results remain fixed known material. No training, model replacement, production change or main merge.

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

`implementation-selection.json` freezes spatial variant1, policy mode3, source/library hashes before final games. Final128 fresh opening groups are checked against prior teacher/evaluation/development states; old evaluations are known material. Both conditions use the same group, model seed, seat and RNG assignment. Each condition has768 games (128×3×2) against frozen g10, always500ms/width8/komi+4. Candidate cap6 versus cap48 is the only setting change; g10 stays cap6. Group-paired win-rate, score-rate and margin differences are reported below. Wins/all includes draws in the denominator; score rate gives draws0.5.

The final table must distinguish nominal cap, completed actual visited depth, evaluation-entry nodes (not unique positions), NPS, action wall time and p95/max overshoot. Cap48 is a separate search-setting diagnosis, not an implementation speed claim. The paired final result below supports an improvement from cap relaxation, while remaining below g10.

## Artifacts and reproduction

New sources `nnue_policy_conv.pyx`, `nnue_conv_kernels.h`, `nnue_conv_adapter.py`; build `scripts/build_nnue_policy_conv.py`. New development/measurement/components/validation/holdout processes have completed and must not be rerun as recovery. `nnue_conv_campaign.py` is one-shot and completed as `blokus-nnue-conv-depth.service`; do not restart or change selected files while active.

Executed once after computation completion: `nnue_conv_audit.py`, `nnue_conv_summary.py`, then generic archive/verify with ROOT overridden to `artifacts/nnue-conv-depth`, each once. The audit is complete. Archive verification and browser evidence are stored separately after finalization. PR6 and VPN8766 read-only research page are the delivery scope; g10/main/8765 and human records remain protected.


## Final paired results

All1,536 games completed in1,424.960 wall seconds with8 workers×1thread; updates0. Audit10.538 seconds: legality, pass/terminal scores, exact tasks/model/source/library, all seeds/seats verified. No start or post-start sharing with4,328,790 known states. There are135 repeated trajectory sets across conditions/seeds, retained within opening clusters rather than treated as additional independent evidence. Selection was frozen before final results.

| Same latest implementation versus g10 cap6 | Candidate cap6 | Candidate cap48 |
|---|---:|---:|
| Games / independent opening groups |768 /128|768 /128|
| Wins / draws / losses |269 /27 /472|298 /26 /444|
| Win rate (wins/all), group95% interval |35.03% [32.16,37.89]|38.80% [35.94,41.54]|
| Score rate (draw=.5), group95% interval |36.78% [33.92,39.52]|40.49% [37.69,43.23]|
| Mean komi-adjusted margin, group95% interval |−3.863 [−4.391,−3.357]|−2.815 [−3.340,−2.311]|
| Mean action wall ms |112.980|313.525|
| p95 / maximum action ms |385.911 /555.443|500.048 /567.963|
| Actions over525ms |1 /9,977|152 /10,012|
| Mean completed actual visited ply (available n) |5.804 (8,265)|6.923 (8,417)|
| Maximum actual visited ply |6|17|
| Mean evaluator-entry nodes/action |9,847.64|39,629.86|
| Entry nodes / total action seconds |87,163|126,401|
| Mean policy-path ms/action |100.622|270.692|

The paired cap48−cap6 opening-cluster bootstrap (10,000 draws; all3seeds and seats retained within each group) gives win-rate difference **+3.776 percentage points [1.823,5.729]**, score-rate **+3.711 [1.951,5.534]**, mean margin **+1.048 points [.790,1.319]**. This supports a benefit from allowing deeper search at the same500ms ceiling. Both remain below g10; it does not establish general superiority or justify deployment. It is not a speed-only comparison: the implementation is identical and the cap is changed.

Cap6 completes its nominal cap on8,112/9,977 actions. Cap48 completes nominal48 on2,567/10,012 actions, but completed actual visited depth reaches at most17ply: terminal/pass/TT behavior makes nominal iteration depth different from physical visited depth. Actual-depth statistics omit missing measurements rather than invent zeros. Nodes are evaluation entries, not unique states. NPS between different search paths is descriptive, not the fixed-work speed ratio.

Longer search increases wall use and overshoot;525ms exceedances rise substantially, and the maximum is not improved. The500ms budget is a soft limit, not a strict latency guarantee. Policy-path cost remains about89.1% of cap6 wall time and86.3% of cap48 wall time, including candidate/bridge/rank work. The implemented convolution improvements are substantial, but the remaining cost cannot be equated with convolution alone. Stop this finite stage rather than extending an unbounded micro-optimization loop.

The common fixed-work table above and this paired strength table are deliberately linked by the same selected implementation. Earlier stages do not receive fabricated same-opening strength values; their historical match results use different openings. Evaluator/policy microseconds and whole-search speed are distinct measurements, with documented API boundaries. All seed/seat outcomes and confidence intervals are in results.json.

### Combined performance and strength reference

| Selected implementation / search cap | Evaluator refresh / delta+head, Python-inclusive | Policy wrapper, same development set | Same-work direct speed vs original | Match NPS (path-dependent) | g10 win / score rate |
|---|---|---|---|---:|---|
| convolution spatial SIMD /6 |1.385 /0.840us|12.800us|7.839×|87,163|35.03% /36.78%|
| same implementation /48 |same evaluator|same policy|same implementation; cap is a separate setting|126,401|38.80% /40.49%|

Micro/fixed-work values are the new common development comparison; strength values are independent paired holdout matches. They are not interchangeable measurements. Older-stage same-holdout strength was not evaluated and is not fabricated.

Final storage: one archive,1,566 entries, save0.350s / decompression and hash verification0.111s, success. Chrome390×844 and1440×900 checked final rates/paired difference/detail expansion/Viewer navigation/no horizontal overflow/no exceptions; images and checks in `artifacts/nnue-conv-depth-ui`. Human27 historical record hashes match; g10 verifier passed in audit.8765 unchanged;8766 read-only research page updated after confirming no live match. No model/default/komi change to production, no main merge.
