# Fixed-policy native CPU inference — completed finite campaign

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

Selected mode3 by development only, then frozen source/binary/library hashes in implementation-selection.json. Fresh128groups disjoint from4,290,776known states, including all previous final games and new development states. Each opponent previous-fused and g10 gets128×3seed×2seat=768matches;500ms,width8,max6ply,komi second+4. Eight workers,one thread each. New blokus-nnue-policy.service has23h safety stop and fixed plan absolute24h deadline. No automatic rerun. Final audit and cluster CI/timing tails are complete; results and previous stages are retained on VPN8766/nnue. 8765, g10/gen4, humanDB and production defaults unchanged.

Supplementary boundary/cache probes are in boundary.json, run on a spare pinned CPU during final evaluation, so they are not mixed into the isolated selection speed ratios. Five full-rank discrepancies include reference/native logits and rank positions and top8 boundary gaps. Cache-hit inference, uncached inference and ranking have separate median/p95 values. Final audit/summary scripts are prepared but must not run until computation-complete.


## Final outcome

New128opening groups ×3seeds ×2seats per opponent. No model or implementation reselection after final games.

| Opponent | W/D/L | Win/all (95% cluster CI) | Score rate (95% CI) | Mean points (95% CI) |
|---|---|---|---|---|
| previous-fused |408/25/335|53.13% [50.52,55.60]|54.75% [52.34,57.16]|+1.8125 [1.3945,2.2318]|
| g10 frozen |261/38/469|33.98% [30.86,37.11]|36.46% [33.53,39.39]|−3.7188 [−4.2487,−3.1666]|

10,000bootstrap resamples at opening-group level preserve seeds/seats together. Results support an improvement over previous-fused in this setting; g10 remains stronger. Numerical policy changes and speed both occur, so their separate causal contributions cannot be identified by these matches. Old final results are different starts, not paired improvement estimates. No production adoption.

Against previous-fused, nodes/action9086/7565, action mean163.685/234.898ms, NPS55,511/32,204 (sum entries divided by sum action wall time; not unique positions and paths differ). Nominal completed iteration5.038/4.541; actual visited depth in completed iterations5.578/5.196 on8612/8320actions respectively. 7730/9907candidate actions finish cap6; cap saturation limits the possible benefit of further speed at this setting. No untested deeper match-strength claim. g10 actual visited ply remains unmeasured.

p95 action500.043/500.107ms; >525ms10/9907 versus20/9864, >550ms3versus8. Maximum569.958/568.092ms did not improve;500ms is a soft limit, and OS scheduling/native kernel blocks can exceed it. Policy-path mean152.566/224.283ms,93.2% of candidate action cost, includes packing/bridge/ranking/caches, not only NN math. A high remaining percentage does not negate measured absolute savings. Conv scalar/native22.31us versus Torch19.33us did not improve; direct-native without reuse/SIMD has essentially no full-search gain. Further work would need to address convolution and cap saturation, not claim this implementation reaches unlimited speed.

## Achieved performance, accounting and preservation

Evaluator is unchanged from the previous stage: full refresh+head Python-inclusive1.55us/native-internal1.143us, delta+head Python-inclusive0.82us/internal0.214us. These are saved prior measurements, not rerun or multiplied into a new cumulative ratio. Current policy-only warmed median72.93→40.27us. Supplementary boundary uncached inference101.48→56.02us,cache-hit~0.150us for both,ranking3.11→2.77us; these spare-core concurrent probes are explicitly separate from isolated selection benchmarks. Current60fixed-depth2 conditions all have identical nodes/root order/chosen move; new whole-search speed1.662× is on this stage's development distribution. Previous2.767× result used other development states; their product is not a directly measured cumulative speed.

Campaign wall1173.664seconds,8workers/1thread; audit11.954seconds; new training updates0. All1536records passed legal replay/scoring/fixed tasks/seed-seat/model/source/library checks. Known4,290,776states have0start and0post-start overlap.37duplicate trajectory sets remain clustered, never extra independent samples. No prior training or match generation rerun. Full seed/seat/tails/intervals in results.json. Host flags and libmvec dependency hash in reproduction/build.json and build-verification.json; model manifests reference original unchanged g5/g0/g5 checkpoints. Rebuild via scripts/build_nnue_policy_native.py on a compatible CPU; compatible system libmvec is required, not bundled. Source, host binary and full new games are saved. Approximate mode3 is explicit in NativePolicy and implementation-selection.json; exact previous TorchScript remains available.

Archive creation0.348seconds,one bundle/1565entries; decompression/hash verification0.111seconds passed. Restore archives into a separate directory, verify manifest hashes, and retain original frozen models from this PR checkout; never rerun the campaign to restore data. Receipt files are outside the archived payload. Chrome390×844/1440×900 verified final rates/intervals, detail toggle, Viewer link, no page overflow/errors; screenshots in artifacts/nnue-policy-ui. Console-only display restart after live inactive confirmation, PID4014550. 8765 remains PID3840137, old27human record raw hashes unchanged, frozen g10 dependencies verified by audit. No main merge, production model/default switch or public deployment. This finite policy-native stage is complete.
