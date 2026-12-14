# NNUE implementation speed study — completed

Seq75 authorizes implementation optimization only. Selected CPU NNUE g5/g0/g5 for seeds1751401/2/3 and g10 candidate policies are frozen. No training, production model replacement, main merge or old match replay. `artifacts/nnue-speed/plan.json` fixes the 24h local cap and comparison conditions.

Development set:72 known saved states,12 each early/middle/late/forced pass/terminal/many legal moves. Microbenchmarks use5 warmups31 repeats,1thread pinned to one CPU; phase-specific raw medians/p95 are saved. Ryzen9950X3D, machine flags in machine.txt. Native compiler uses clang18 via installed ziglang, `-O3 -march=native -ffp-contract=off`, no fast-math. Host-specific library must be rebuilt on another CPU. Original frozen sources remain unchanged.

Stage1: state clone uses explicit copies of the three mutable lists (parent remains unchanged) instead of deepcopy. Median of per-position medians4.31→0.83us. Float native full evaluator18.10→15.77us; head5.15→3.96us. Native sparse delta3.65→4.74us is slower, not hidden. Terminal bypass timings are distinguished by phase in raw data. Full evaluator maximum point error2.86e-6 on72states. Random legal trajectories across3seeds verify float incremental/full equivalence and parent/undo/pass/terminal behavior. No candidate or time-check removal.

Stage1 fixed-depth search profile is instrumented and **not** a valid speed denominator. Separate unprofiled ablation uses identical depth2/nodes/moves,5warmups31 repeats. Median-work sums across representative-seed development states: old .22024s, clone .20015s, native .19325s, TorchScript .17564s. Policy factorization .16831s was rejected: floating reassociation changes seed1751402 candidate ranking despite only3.8e-6 logit difference. TorchScript logits and full candidate orders agree across3seeds.

Stage2 shares the exact fallback/root policy inference with a one-state cache and constructs a single-policy batch without collate stacking. No cross-game cache. Three-seed interleaved measurements: summed per-state old medians .670576s vs optimized .498898s =1.3441x (about25.6% less time). Root scores tolerance .002 points, candidate order, chosen move and nodes identical in all nonterminal cases. These are small fixed-depth workloads, not a claim of equal speedup at500ms. Full-node counts count evaluate calls, not unique states. Instrumentation separately counts entered visit calls/max visited ply and completed-iteration visited ply; TT hits and completed nominal depth have different meanings.

Independent Q12 diagnostic: int16 weights,int32 accumulator,int64 head sums. Weight overflow fails rather than silently saturating. Only the original clamp[0,1]/ReLU saturations remain. Conservative absolute bounds verified for all3models. Incremental integer accumulators exactly match full recomputation on random games. Max point errors0.03899/0.02286/0.02859; timings and bounds in quantization.json. This approximate variant is NOT used for the main final comparison. SIMD availability/compiler flags are machine-specific; no universal evaluations-per-second target is claimed.

Final holdout:128 fresh starts,8/10/12 legal opening plies,disjoint from4,221,021 known states including old training/depth and all previous NNUE records. Fixed before outcomes, same3seeds/seat swap for both opponents =768 each against oldNNUE and g10. Both sides500ms,width8,max6,komi second+4. Implementation chosen by development correctness/speed, not final outcomes. Matched groups retained for interval calculation. Full replay and post-start sharing audit completed: no known-state overlap. Depth48 diagnostic is separate from the main capped comparison.

Finite campaign `blokus-nnue-speed.service`; hard cap23h, per-move absolute24h plan deadline. No automatic rerun; files/tasks/source/library/model hashes retained. Final results and time-overrun tails are below; archive and browser verification are saved separately. Shared-host contention is a limitation, not an isolated hardware laboratory.


## Final fixed-time comparison

Final implementation was frozen before outcomes. Each opponent uses the same 128 opening groups, three seeds and both seats (768 games); bootstrap resamples whole groups 10,000 times, retaining paired seats and seeds. Win rate includes draws in the denominator; score rate assigns draws 0.5. These intervals quantify variation over these opening groups with the fixed three models, not uncertainty over all possible training seeds.

| Opponent | W/D/L | Win rate (95% group interval) | Score rate (95%) | Mean points (95%) |
|---|---|---|---|---|
| Old NNUE | 383/18/367 | 49.87% (48.83–50.78) | 51.04% (50.26–51.82) | +0.395 (+0.253–+0.547) |
| g10 frozen | 210/28/530 | 27.34% (24.22–30.34) | 29.17% (26.11–32.16) | −6.303 (−6.949–−5.674) |

This supports a small score-rate/point improvement over the old implementation at 500ms, not broad superiority. The win-rate interval includes 50%; g10 remains substantially stronger. No model or implementation was reselected using these results. Previous g10 results used different starts and are not a paired improvement estimate.

In the old-NNUE matchup, optimized/old NPS was 15,139/11,244 (1.346x), mean nodes 4,517/3,525 and nominal completed depth 4.132/3.985. These are descriptive costs along different game paths, not a fixed-work causal comparison. Nodes count evaluator entries, not unique positions; visit entries include TT early returns. Actual completed-iteration visited depth is reported only on searched moves (forced passes have no search). g10 lacks actual-visited-ply instrumentation; no value is invented.

Time p95 was 500.165/500.215ms and maximum 593.243/584.986ms. Over 525ms:96/81 moves; over 550ms:35/37; over 1s:0/0. Thus tail improvement is not established. Deadline checks remain unchanged and a policy/evaluation call is not preemptible. Candidate policy still consumes about73% of optimized time (217.8ms of298.4ms mean); native accumulator work remains slower. Eliminating only the remaining non-policy portion would have an idealized ceiling around1.37x; this Amdahl bound assumes unchanged work and is not a measured promise. Further gains require preserving policy rank while reducing its cost and addressing call granularity. This finite study stops without silently changing search semantics.

## Separate depth-cap diagnostic

60 nonterminal known development states × old/fast × cap6/48 =240 runs, representative seed1751401,500ms,one thread,75.793s total. One timing run per condition, fixed order, not a final strength test or an implementation selection step. Twelve terminal states were already covered by correctness/microbenchmarks and excluded from this search diagnostic.

Early and many-legal states remained at4 completed actual ply for both caps. Middle old stayed4; optimized averaged4.67 at either cap (cap6 mean466ms versus cap48 500ms). Late actual completed visited depth rose5.33→7.42 for both implementations. Late nominal iteration depth rose6→45.33/46.67 because terminal paths are shorter; it does not mean45 real plies. Thus cap6 can hide extra late-game search, while relaxing it did not increase completed middle/early depth in this sample. No cap48 match-win claim is made. Raw per-state stats and phase means are in depth-diagnostic*.json.

## Correctness, accounting and reproduction

All1,536 new games passed legal move/pass/terminal/score/task/opening/model/source/library audits in9.353s. Starts and post-start states share0 states with the4,221,021 known-state reference. There are189 repeated-trajectory sets, retained as paired evaluation outcomes within opening clusters rather than independent new evidence. They are not training examples. Depth4 added30 checks across3seeds: candidate order, move and nodes identical; maximum root-point difference3.10e−6. Six related tests pass. Existing g10 bundle and old human records are separately preserved.

The final8-worker,1thread/worker campaign took1,605.357s wall time. No training or new optimizer updates occurred in this optimization phase. Microbenchmark, quantization, diagnostic, summary and audit timers are separately stored; they are elapsed worker time, not pure CPU core utilization. All work fits the local24h bound; no paid/GPU execution. Both campaigns are stopped.

Source and host library snapshots are in artifacts/nnue-speed/reproduction, with SHA256 manifest. Frozen selected NNUE weights remain under artifacts/cpu-nnue/models and g10 under models/g10-frozen, already included on this research branch. On a different CPU rebuild the native library using nnue_fast.py's compiler path; do not execute this host -march=native binary blindly. A new checkout needs the documented CPU Torch/NumPy environment and a C compiler (this host uses ziglang clang18). No Stockfish source/weights are copied. To inspect results, use the saved JSON or VPN /nnue; do not invoke campaign/prepare/measurement commands to view them. Archives contain all new game records and reproduction inputs; archive-verification.json records decompression/hash verification. Main and production AI defaults remain unchanged.


## Continued seq75 scope

The results above complete only the first optimization stage. The broader autonomous optimization continues in [NNUE_FUSED.md](NNUE_FUSED.md), with separate artifacts/nnue-fused and a new24h bound. The prior1,536games/results remain immutable known evidence, not rerun or used as the new final holdout.
