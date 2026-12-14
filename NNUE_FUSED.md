# NNUE fused CPU implementation — completed finite campaign

Continuation of seq75, retaining NNUE_SPEED.md and its1536matches as known stage1 evidence. No retraining/weight changes, main merge or production switch. Plan/24h deadline fixed in artifacts/nnue-fused/plan.json before new measurements. Old campaign inactive; new finite blokus-nnue-fused.service uses8workers/1thread each,23h safety cap plus absolute plan deadline.

## Bottleneck profile and implementation

On the72known development states,5warmups31repeats,one pinned CPU thread (Ryzen9950X3D), representative median component times: native legal scan14.58us,scan+features15.07us,complete observation41.76us,conv19.19us,global6.70us,position/local gather6.32/6.81us,concat5.32us,policy linear1/tanh/linear2 10.91/6.40/2.98us,rank2.41us. Eager policy91.60us versus prior traced graph66.34us. These prepared-input probes are not additive end-to-end timings; full per-state median/p95 in profile.json. Existing native legal scan was already used; this does not claim its speedup anew.

New Cython3.2.2 module compiles state transition,accumulator update,head and recursive alpha-beta loop together. C position uses eight uint64 board words,remaining masks,last-piece/turn/pass scalars. Fixed-size stack accumulator/child storage eliminates NumPy allocation and Python calls at each leaf/edge. TT/policy/leaf caches remain Python dictionaries accessed from compiled code; interior fixed-policy inference remains a Python bridge into the unchanged TorchScript native tensor kernels. This is a fused hot path, not an assertion that every byte is pure C.

Observation packing now computes board/frontier/state features and calls the same ordered native placement scan inside the module, reusing owned board/state/candidate/cell buffers. Consumption is synchronous on CPU; buffers must not be shared concurrently or retained as snapshots. Candidate order, all float feature bytes and logits agree exactly. The policy weights,math,all candidate enumeration,top8 semantics,TT bounds,time-check placement and komi4 remain unchanged. Parent positions are copied into native stack storage, so unmake means discarding that child; no parent mutation. No branch or evaluation removal is used as the claimed speedup.

C compiler clang18 via ziglang, -O3 -march=native -ffp-contract=off, no fast-math. Host-specific binary and source hashes will be archived; another CPU must rebuild. No Stockfish code/weights used. Build: CPU environment with Torch/NumPy,Cython3.2.2,ziglang, then `python scripts/build_nnue_fused.py`. Frozen original library/source remain separate.

## Fixed work and numerical gates

Interleaved oldPython/previousfast/fused and reverse order,5warmups31repeats,3seeds,60nonterminal states per seed,depth2: sum of per-state medians682174/509106/246545us. Fused is2.767x oldPython and2.065x previousfast. All candidate orders/chosen moves/nodes agree; point tolerance.002 was fixed beforehand and unchanged. Thirty depth4 comparisons also agree;24random complete legal trajectories verify exact observation/logit/rank,incremental/full accumulator,pass/terminal/turn,score and parent preservation. Invalid terminal transitions and tiny-budget legal fallback tested. Final helpers added after timing do not change search/packing kernels.

Representative medians of state medians, measured anew on the same transitions:

| Measurement | oldPython | previousfast | fused |
|---|---:|---:|---:|
| full refresh+head,Python inclusive |21.00us|17.62us|1.55us|
| delta+head,Python inclusive |8.74us|8.76us|0.82us|
| full observation |44.31us|same observation|11.48us|

Fused delta includes native state transition; old/previous delta use a prepared child, so this is conservative rather than identical API overhead. Native internal repeated-loop full refresh+head1.143us and transition+delta+head0.214us exclude Python conversion/return; wrapper-inclusive measurements include them. Full/p95 per state in measurement.json and boundary.json. A separate diagnostic-return probe5.60us includes both kernels plus arrays; it is not a single evaluation time. Internal loop1000 repeats and boundary31samples are distinct. No universal million-evals/s goal is asserted.

Rejected factorization is diagnosed explicitly:1/180development cases changes full candidate rank through tiny reassociation errors; top8 order/set happened to remain unchanged on these states, not guaranteed globally. Exact-rank gate still rejects it. Rank gaps/ties/examples saved, no tolerance adjustment. Prior Q12 is still not selected: max point errors.039/.023/.029 versus fixed.002float gate, head about4us similar to float3.96us and no demonstrated full-search gain. Saved bounds/timings are reused without recomputing prior study.

An exact two-block TorchScript policy with a deadline check after conv/global was implemented and tested. All180outputs identical and deadline exception works. Summed medians19410us versus18896us (2.7% slower), so it is not chosen under the predeclared speed criterion. It shortens a non-interruptible block but cannot preempt a kernel or OS scheduling; therefore no maximum-tail improvement is claimed from that diagnostic. Selected implementation keeps existing time checks and reports actual500ms tails.

## New final comparison

128fresh opening groups fixed before selection; disjoint from4,253,625known states, including all stage1 finalgames. Same3seeds/seat exchange against g10 and previousfast =1536games,500ms,width8,depth6,komi second+4. Selection fixed by development correctness and speed only, no final-result reselection. Campaign and full legality/hash/shared-state audit completed. Group intervals and timing tails are retained in results.json. Previous final outcomes are not new paired controls.


## Final results and interpretation

| Fixed opponent | W/D/L | Win/all (95% opening-cluster CI) | Score, draw=0.5 (95% CI) | Mean points (95% CI) |
|---|---|---|---|---|
| previous-fast |412/20/336|53.65% [51.56,55.86]|54.95% [52.80,57.16]|+1.671 [1.309,2.035]|
| g10 frozen |233/20/515|30.34% [27.21,33.47]|31.64% [28.52,34.77]|−5.074 [−5.688,−4.443]|

Each row768games/128independent opening groups,3seeds and exchanged seats. 10,000bootstrap resamples preserve every seed/seat within each opening. All seed/seat details are in results.json. Direct comparison supports an improvement over previous-fast in this fixed setting; g10 still clearly wins. No production adoption or final-result reselection. The previous-stage g10 result used different starts, so its difference is not a paired treatment effect.

Against previous-fast, summed nodes / summed action wall time is31,535 versus15,100 NPS; these are evaluator entries, not unique states, and different search paths make this descriptive rather than the fixed-work speed experiment. Mean nodes7586/4624; nominal completed iteration4.696/4.095. Completed actual visited ply5.161/4.640 is available for8670/8385 actions respectively; pass/no-search rows are not silently filled. g10 actual visited ply remains unavailable.

Action time p95=500.111/500.165ms, maximum572.528/583.833ms; >525ms27/9934 versus78/9891, >550ms12/24. This sample improves observed tails but does not guarantee a hard deadline or universal maximum reduction. GPU not used; eight one-thread workers, shared host. Fused policy path229.713ms of240.558ms average action (~95.5%) now dominates; value1.057ms and accumulator1.702ms are separate. That percentage increases because other costs fell and more nodes are searched, not because policy weights changed. TorchScript, bridge, enumeration, packing and cache costs remain in the policy path. No claim of fully native policy or unlimited speed.

New cap6/48 diagnostic on the same known development states (240conditions, representative seed,72.943seconds) is separate from final matches and selection. Early/many-legal states remain actual completed4ply; middle fused5.667 versus previous4.667, unchanged by cap48. Late actual completed5.333→7.417ply for both; fused nominal48 does not mean48real visited plies. Late mean runtime16.03→28.86ms fused versus34.03→110.61ms previous. No cap48 match-strength claim.

## Audit, preservation and reproduction

All1536saved games passed legal replay, terminal scores, komi, fixed tasks, prefixes, seed/seat/model/source/library hashes. Audit10.223seconds. Start and post-start sharing with4,253,625known states are both0. There are21duplicate trajectory sets; these remain within opening clusters, not extra independent evidence. Campaign1442.717seconds; training updates0. Diagnostic/measurement/audit times are separate from campaign wall time. No saved old games or training were rerun.

Frozen original NNUE checkpoints remain under artifacts/cpu-nnue/models; selected g5/g0/g5 identities and SHA256s are in plan.json. reproduction/ contains selected source and host binaries; implementation-selection.json binds hashes. Build with scripts/build_nnue_fused.py on a compatible CPU using the recorded dependencies; host -march=native binary is not portable to arbitrary CPUs. Use FusedPolicy, FusedSearch and set policy.packer=search.packed_observation as in nnue_fused_campaign.py. No automatic latest model reference. Prior NNUE_SPEED.md and artifacts/nnue-speed remain unchanged evidence.

Read-only VPN8766/nnue shows both stages, real final results, full intervals and seed/seat/timing details. Chrome390×844/1440×900 verified rates, detail toggle, no horizontal page overflow, Viewer link and zero page exceptions; screenshots in artifacts/nnue-fused-ui. Only console restarted after live inactive check (PID3999471). 8765 remains PID3840137, old27human-record raw hashes unchanged, g10 verification in audit passed. No main merge, model adoption, human DB edits or public deployment.

One archive preserves1577entries with source/host binary snapshots and all new games/measurements. Creation0.337seconds; decompression SHA256 verification0.106seconds passed against every original. Manifest: artifacts/nnue-fused/archives/manifest.json. Restore tar into a separate directory, verify hashes, and retain the frozen models from the same PR checkout; do not invoke campaign/holdout generation to restore data. Archive receipt files themselves are outside the archived payload. UI rollback is restoring the prior nnue.html/nnue_console.py only; no model or database rollback is involved.
