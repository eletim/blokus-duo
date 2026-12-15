# Native search control and policy stage (seq95)

Status: this finite seq95 stage is complete; mode3 stayed fixed before and throughout all1,536new held-out games, now audited. The preceding1,536game campaign completed and was audited without restart. This is a separate finite stage, not a restart of seq82/84. `artifacts/nnue-native-control/plan.json` fixes the 24-hour local ceiling, three checkpoint identities, unchanged policy/width8/komi4 and selection gates before outcomes. No training, new NN structure, production switch or main merge.

## Profile and prioritized changes

A separate instrumented copy of the integrated implementation ran depth4 on 21 known development states. In its recorded timed search, policy accounted for about95%; native inference54%, packing22%, ranking/candidate construction19%, keys+TT under1%. These are instrumented shares including timer overhead, not additive uninstrumented kernel benchmarks. Baseline/instrumented sum of median search times was333.465/306.298ms: code-layout and profiling disturbance make small component differences unreliable. The result argues against expecting a large gain from TT replacement alone.

Three explicit variants will be compared against both previous convolution and latest integrated on the same972policy/63depth2 conditions,3seeds,5warmup31interleaved repetitions and pinned one-thread CPU. Every legal candidate is still scored. Separate prior7.839× and1.201× ratios will not be multiplied.

1. Replace recursive Python state-byte/tuple keys, TT/leaf/policy dictionaries and move lists with an exact native growable hash table and contiguous move arena. Entire88-byte position and depth/kind are compared on collisions. No eviction or lossy replacement; width is immutable for the object and caches reset per action. Map growth preserves all entries, and candidate offsets remain valid across reallocations. Native recursion, position, accumulator, policy and caches are connected without Python containers per ordinary internal node. Root fallback, output statistics and exceptional tie ordering retain Python boundaries.
2. Replace full qsort for a narrow returned prefix with bounded descending insertion across **all** scored candidates. Unique top entries have the same order. Any tie within or across the selected threshold uses the original Torch argsort; ties strictly below a unique prefix cannot change its result. Public full-rank queries still sort all entries. This reduces rank work, not candidates, width or evaluation calls.
3. Explicit output-channel SIMD for global/value/policy dense layers. Each lane accumulates inputs in the original order, float32, no FMA; tanh/prior and the existing convolution remain unchanged. This targets the measured inference majority. No approximate activation, quantization, weight or architecture change.

`nnue_native_control.pyx`, `nnue_control_map.h`, `nnue_control_kernel.pxi`, `nnue_control_dense.h` are independent. Preceding selected source/library hashes remain untouched. Generalized unsupported settings are rejected; tiny-budget fallback and existing time-check locations remain.

## Correctness and memory evidence

24new complete random trajectories,83passes,3seeds: observation bytes, logits, full and top8 ranks agree with preceding convolution policy; input/output ownership, parent state, make/undo semantics, terminal komi perspective, incremental/full accumulator (8e-6) and point outputs (.002) pass.30depth4 cases preserve chosen moves, roots, nodes, visits, TT hits and cutoffs. Four additional depth6 memory workloads match all those fields and root scores exactly across convolution/integrated/native. Random/adversarial top-prefix tests cover1–4096candidates, ties above/below/at the boundary and nonfinite rejection.

Native map stress covers50,000entries through resizing/three clear-and-reuse cycles. A separate forced8-bit hash build covers4,096keys with deliberate full-hash collisions and exact retrieval. The first C harness crashed because it placed allocation inside assert while zig -O2 defines NDEBUG. The harness was corrected to allocate separately and compiled with -UNDEBUG; failure and diagnosis are preserved. This was a test-harness failure, not a campaign failure. ASAN linking lacked its runtime, so no sanitizer coverage is claimed.

Separate fresh processes use the same four depth6 states and one thread. Max process RSS (includes Torch/models/allocator) is573,800,448/580,706,304/546,787,328bytes for convolution/integrated/native. Max Python traced allocations are16,667,390/18,431,768/12,264bytes. Native cache allocation is separately counted, up to10,223,616bytes; tracemalloc does not see native malloc. These quantities are not added to RSS, and traced runs are not speed measurements. Native capacity is retained between actions, with contents cleared; report this tradeoff rather than calling memory zero.

The test-only collision-mask hook changed debug binary bytes; a second identical final build is byte-identical. The waiting benchmark process was stopped **before any measurement**, so it cannot benchmark an older imported library. This is logged, with no old games or measurements rerun. Old validation covers the same arithmetic; final-binary depth6 memory comparison and final tests cover the hook's default full64-bit hash behavior.

## Completion scope

The preceding campaign and this new128opening groups×3seeds×2seats comparison are complete, including audit and archival verification. No further games or training are pending within this finite stage. Report group confidence intervals, actual completed ply, nodes/policy throughput, p95/max overshoot and memory separately from fixed-work speed. No small-edit repeated match campaigns. All prior games, training, human records, g10/main and8765 are preserved; PR6 and VPN results only.


## Common speed result and frozen next evaluation

The one-shot common comparison ran after the preceding campaign completed.972policy/63depth2 conditions already include all3seeds. Every observed logit/full rank/top8 and all fixed-work move/root order/node/visit/cache-hit/cutoff/policy-call/value-call counts agree. Sum per-condition medians/p95 (not pooled percentiles):

| Variant | Median sum ms | P95 sum ms | Speed vs integrated |
|---|---:|---:|---:|
| Previous convolution |26.929|27.687|0.907|
| Integrated |24.414|24.564|1.000|
| Native map only |25.663|25.851|0.951|
| Plus bounded rank |21.719|21.906|1.124|
| Plus dense SIMD (selected) |21.498|21.671|1.136|

The larger cache restructuring alone regresses4.9%; its memory reduction does not imply speed improvement. Bounded rank supplies the useful speed gain. Explicit dense SIMD adds only about1.0%over bounded rank; do not claim a large or universal advantage. Selected mode3 clears the preregistered1.05gate. Same-work2,538evaluation entries/345policy calls give integrated/selected NPS103,959/118,056 and policy calls per full-search second14,132/16,048. These are evaluator-entry counts, not unique nodes or pure policy throughput. Public API median-of-state-medians full/bounded rank1.450/1.340us; prepared kernel old/dense15.200/15.100us; their p951.555/1.410 and15.560/15.210us. These Python-boundary microbenchmarks are separate from native internal ranking and cannot be summed to explain search time.

`implementation-selection.json` fixes source/library hashes and mode3 before new outcomes.128new starts have zero overlap against4,395,897known states, including all preceding games and complete development trajectories. New one-shot service `blokus-nnue-control` evaluates768games each against integrated cap48 and g10cap6; both500ms,width8,komi4,candidate cap48,8workers×1thread. No new training. Source/binary changes and restart are prohibited while it runs. Final strength/tails/audit are below; the old integrated result did not select this implementation.


## Final held-out strength and timing

Same500ms,width8,second-player komi4; candidate and previous integrated cap48, g10 cap6. Each row128freshopening groups×3seeds×2seats=768games.95%intervals resample opening groups10,000times, retaining seed/seat pairing. Models and implementation were not reselected.

| Opponent | W/D/L | Win rate [95%CI] | Draw-half score [95%CI] | Mean points [95%CI] |
|---|---:|---:|---:|---:|
| Previous integrated |377/28/363|49.09% [47.66,50.39]|50.91% [49.93,51.95]|+0.090 [−0.066,+0.249]|
| g10 frozen |310/33/425|40.36% [37.37,43.36]|42.51% [39.45,45.44]|−1.290 [−1.802,−0.776]|

The direct score and point intervals cross equal performance: **this sample does not establish a strength gain**, despite the measured1.136×fixed-work speed gain. The candidate still loses to g10. Older g10 percentages use different groups and cannot establish a paired improvement. No adoption or production change.

| Cost versus previous integrated | Native candidate | Integrated opponent |
|---|---:|---:|
| Measured actions |10,022|10,021|
| Mean / p95 / max action ms |292.517 /500.031 /504.152|299.462 /500.030 /502.952|
| >505ms / >525ms actions |0 /0|0 /0|
| Completed actual visited ply mean (n) |7.461 (8625)|7.356 (8613)|
| Maximum actual visited ply |18|18|
| Evaluator-entry NPS |223,774|190,348|
| Policy calls / measured policy second |57,483|53,061|
| Policy mean ms / fraction of action |256.816 /87.8%|245.858 /82.1%|

These match NPS values contain different paths and workloads; they are not the1.136×same-node benchmark. Policy timing includes its boundary/packing/ranking work and initial fallback; call counters exclude that fallback, so this ratio is not pure neural-kernel throughput. Policy remains the dominant cost even after Python recursive containers are removed. Native map-only remains slower in the fixed-work ablation. Explicit SIMD over the compiler's existing vectorization adds little here; these results do not demonstrate a hardware limit.

Against g10 the candidate takes mean298.076ms,p95500.031,max503.951,zero505/525ms overshoots in10,037actions. Completed actual-ply mean7.392(n8548),maximum19; evaluator-entry NPS226,411,policy57,510calls/measured policy second,mean261.988ms (87.9%). g10mean335.449ms,p95500.199,max593.828;525ms overshoots44/10,088. g10 lacks policy_seconds and actual visited-ply instrumentation; its policy throughput is null, not fabricated. A reporting denominator bug initially divided the missing policy time by epsilon; results and summary source were corrected before publication/archival, with a correction receipt. No games, CIs or benchmark results changed.

Nominal cap48 and repeated terminal returns are not48actual plies. Across both matchups the candidate has20,059measured actions,none over505ms; many exceed500ms slightly. No hard500ms guarantee or absence of future OS/kernel delays is inferred.

## Memory, preservation and conclusion

In500ms games native table capacity is retained between actions. Allocated native cache capacity averages49.31MB (versus integrated)/49.85MB (versus g10),p9580.74MB,maximum160.43MB per search object, up to660,874entries. This is **not** the10.22MB maximum of the separate fixed-depth6 memory experiment, and not process RSS. More nodes and allocation-capacity retention explain why the shallow experiment cannot bound match memory. Peak whole-worker RSS during matches was not instrumented; no claim is made that every real-match process uses less memory than the predecessor.

All1,536games pass legal replay/task/model/seedseat/source/library/g10/komi checks.4,395,897known states have zero start and poststart overlap.261duplicate trajectory groups stay clustered; they are not independent extra evidence. Audit11.801s. Eight single-thread workers on local AMD Ryzen9 9950X3D (16physical cores/32logical CPUs),pinned logical CPUs0–7; benchmark CPU0,1thread. Campaign1,602.909s,training0. The absolute24h plan was met. Per-seed/seat, point/score intervals, complete timing statistics, RNG/task records, sources and compatible host binaries are archived and hash-verified. Existing g10/gen4/main/8765 and29human records remain unchanged.

This finite stage answers the requested large structural experiment: recursive state/evaluator/policy/TT/cache are connected natively, memory allocations and exact rank work were reduced, a regression was retained, and speed improved1.136×with no established strength gain. Remaining policy cost and real-game memory retention are documented. Further architecture/training, production adoption or main merge are outside this delivery.
