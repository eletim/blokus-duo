# NNUE fused CPU implementation — in progress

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

128fresh opening groups fixed before selection; disjoint from4,253,625known states, including all stage1 finalgames. Same3seeds/seat exchange against g10 and previousfast =1536games,500ms,width8,depth6,komi second+4. Selection fixed by development correctness and speed only, no final-result reselection. Campaign in progress. Full legality/hash/shared-state audit,group intervals,time tails,archives and browser final result checks remain required. Previous final outcomes are not new paired controls.
