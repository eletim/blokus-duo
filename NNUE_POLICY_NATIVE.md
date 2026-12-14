# Fixed-policy native CPU inference — in progress

Continuation of seq75 after NNUE_FUSED.md. All prior training and two speed-stage results remain fixed known evidence; no rerun. New24h bound and numerical/selection gates were saved in artifacts/nnue-policy/plan.json before measurements. No model/weight/NN-shape/candidate count/width/komi changes, no main merge or production switch.

The previous fused search still spent95.5% in the policy path. This stage implements the complete fixed policy conv/global/position-local gather/linear/tanh/prior/value graph in a single Cython native call, avoiding Torch dispatcher and tensor intermediate creation. The search, exact native observation packing and fixed NNUE evaluator remain the previous frozen modules. Python state conversion/bridge, ranking through Torch and cache dictionaries remain; not a claim of zero Python.

Four implementations separate effects: direct scalar accumulation, shared-prefix reuse, vector tanh, and reuse+vector tanh. The shared81input values (global32+state49) are accumulated once into64hidden channels, then each candidate continues the same native accumulation order with its63dynamic inputs. This preserves the direct native arithmetic sequence, but Torch BLAS reduction order differs. Float32 weights are copied unchanged; no quantization. AVX2 eight-lane libmvec tanhf replaces scalar tanhf only in modes2/3. Compiler -O3 -march=native -ffp-contract=off, no fast-math. Requires compatible x86 AVX2 and system libmvec; its hash/version are recorded, third-party binary is not bundled. Native source and build script plus host binary are saved; rebuild on another CPU. Repeated build produced byte-identical output.

## Predeclared gate and measurement

New32random legal trajectories yield358development states, including pass/terminal. Across3seeds there are978nonterminal policy conditions. Terminal policy calls are rejected; no fictitious policy inference is done at terminal. Warmup5/repeats31, pinned CPU thread, interleaved/reversed implementations. Profiled components use prepared inputs and are not additive totals. Development and final starts were separated before selection. Gate fixed beforehand: max logit error2e-4, top8set change<=1%, order<=2%, fixed-search move change<=2%, fixed-work speedup>=1.15. Prefer exact-rank implementation when speed within5%; otherwise explicitly approximate. Final results never change these criteria.

| Variant | Fixed-work speed vs fused | Policy median us | Max logit error | Full rank changes /978 | Top8 order/set changes |
|---|---:|---:|---:|---:|---:|
| TorchScript reference |1|72.93|0|0|0|
| direct scalar |1.000|64.23|1.43e-5|4|0/0|
| shared-prefix scalar |1.356|48.36|1.43e-5|4|0/0|
| direct SIMD tanh |1.168|54.93|1.43e-5|5|0/0|
| shared-prefix SIMD |1.662|40.27|1.43e-5|5|0/0|

Policy median is median of measured per-state medians; full-search ratio sums per-state medians at identical depth2 across60conditions. All60chosen moves agree for all four implementations; node equality details remain in measurement.json (do not claim strict tree equivalence without reading them). Additional30nonterminal depth4 and3terminal checks passed, input/parent/output ownership, invalid-cell exceptions, all3seeds. Initial validation harness incorrectly called search.act on terminal; corrected to expect terminal-policy rejection, without changing model/search semantics.

This is a rounded **approximate policy implementation**, not globally bit/rank equivalent. Top8 agreement on these development states cannot guarantee all unseen states. Logit/rank/selection deviations and actual match effects will be reported separately. Earlier factorized Torch policy had1/180full-rank changes and unchanged development top8; that earlier evidence is retained, not silently relabeled exact. Prior Q12 diagnostics remain separate, not used or rerun.

Direct native scalar is essentially no full-search improvement despite removing dispatcher overhead: explicit convolution and scalar tanh/dot work replace highly optimized Torch kernels. Reusing common inputs and vector tanh materially improve the whole search. Representative new component profile: Torch conv19.33us,global6.685,position/local gather6.41/6.99,linear1/tanh/linear2 11.66/6.765/3.04,rank2.425; traced graph67.28us. Native mode3 first-call internal medians conv22.31us,global+value2.09,gather+linear+tanh+prior11.95,total36.82us, distinct from warmed wrapper-inclusive40.27us. Component medians need not add. Convolution has not improved; it remains a concrete limitation.

## Final campaign

Selected mode3 by development only, then frozen source/binary/library hashes in implementation-selection.json. Fresh128groups disjoint from4,290,776known states, including all previous final games and new development states. Each opponent previous-fused and g10 gets128×3seed×2seat=768matches;500ms,width8,max6ply,komi second+4. Eight workers,one thread each. New blokus-nnue-policy.service has23h safety stop and fixed plan absolute24h deadline. No automatic rerun. Final audit/cluster CI/timing tails/archive verification/browser final report pending. Current VPN8766/nnue labels this stage in progress and retains earlier results. 8765, g10/gen4, humanDB and production defaults unchanged.

Supplementary boundary/cache probes are in boundary.json, run on a spare pinned CPU during final evaluation, so they are not mixed into the isolated selection speed ratios. Five full-rank discrepancies include reference/native logits and rank positions and top8 boundary gaps. Cache-hit inference, uncached inference and ranking have separate median/p95 values. Final audit/summary scripts are prepared but must not run until computation-complete.
