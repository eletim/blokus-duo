# CPU NNUE integration stage (seq82 / seq84)

Status: all1,536held-out games completed and audited; results fixed. Existing 7.839× common-set result and all prior games remain immutable. No training, model replacement, production change or main merge. Research PR6 only.

## Scope and finite plan

The repaired startup contract, registered Agent and active session agree. Read-only reconciliation found PR6 OPEN at d0e3f208 and all prior NNUE campaigns inactive; production8765 remains PID3840137. `artifacts/nnue-integrated/plan.json` fixes a new local24h ceiling, unchanged g5/g0/g5 checkpoints, same frozen candidate policy, width8 and second-player komi4. Runtime has a23h safety ceiling; no automatic restart. Existing unknown legacy run outcomes remain unknown and were not retried.

Prior Q12, factorization, convolution and split-policy experiments were read, not rerun. New profiling on known development inputs found median-of-state-medians pack9.450us, policy kernel11.590us, Torch rank2.350us, uncached inference22.780us, cached inference0.160us. Independent component timers are not additive end-to-end costs. CPU pinned to one available core, one Torch/OMP thread,5warmups31samples. Host/load metadata are stored. No GPU/paid resources.

## Concrete implementation and ablations

1. Native full sorting of scored candidates; exact Torch fallback whenever duplicate logits could expose unspecified tie ordering. All candidates are scored; no top-k sampling or branch removal.
2. Keep native Position through observation packing, call the unchanged float32 policy computation directly, and return candidate IDs. This removes repeated State conversion, candidate Python object construction, tensor wrappers and Python policy calls inside search. Initial fallback/root retains the original shared cache and RNG behavior.
3. Reuse precomputed exact corner/edge masks and iterate occupied bits instead of repeating grid-neighbor loops.
4. Scan contiguous placement ranges for available pieces. Unavailable pieces were already illegal; every legal candidate remains in the original order with identical feature bytes. No candidate count, width, score, accumulator, TT bound or deadline-check reduction.

`blokus/nnue_integrated.pyx`, `nnue_integrated_kernel.pxi` and `nnue_integrated_scan.h` form a separate module. Old source and libraries are unchanged. TT/leaf/policy dictionaries and Python list values still remain; this is not a claim of a fully allocation-free search. Native sort uses the old Torch operation for ties, preserving observed exact rank rather than inventing a new tie-break.

New independent32random legal trajectories provide356saved development states,972nonterminal policy conditions across3seeds. A first bridge-only ablation measured1.017× rank-only and1.090× integrated versus previous convolution. Its files/source/binary snapshot remain under `stage1-source` and `measurement.json`.

The next common-set comparison adds adjacency/range scans and directly compares all five implementations. Same63depth2 conditions,5warmup31interleaved/reversed repeats, same pinned CPU/thread:

| Implementation | Sum of per-condition median search ms | Direct speed versus previous convolution |
|---|---:|---:|
| previous convolution |28.175|1.000|
| native rank only |27.944|1.008|
| native bridge integration |25.340|1.112|
| plus adjacency masks |24.486|1.151|
| plus available-piece ranges (selected) |23.464|1.201|

Rank alone has little practical benefit; integration and packing account for most of the gain. The two experiments are separate measurements, not multiplied ratios. The previous7.839× result used different states and is **not multiplied** by1.201 to claim a new directly measured original-Python ratio. Per-state median and p95 are in `measurement-stage2.json`.

All972conditions have identical observations, logits and full rank versus previous convolution. All63search conditions retain nodes, visits, cache hits, cutoffs, root order, chosen move and point scores within the unchanged.002 gate. Inherited small rounding differences against the old Torch graph remain; no new quantization or weight change.24complete random trajectories across3seeds verify increments/full recomputation, turn/pass/terminal and parent/accumulator preservation;30depth4 comparisons agree. Ties of sizes1/8/17/33/257/1024, malformed cells and output ownership pass. Six related tests pass, including tiny-budget fallback. Build is byte-reproducible on this host; compiler clang via ziglang, -O3 -march=native -ffp-contract=off, AVX2/libmvec requirement. Other hosts must rebuild compatibly.

## Frozen final comparison

`implementation-selection.json` fixes mode4 and source/library/model identities before outcomes.128new opening groups, checked against4,360,137known states including complete development/validation trajectories. Each opponent receives128×3seeds×2seats=768games: previous-convolution cap48 and g10 cap6. Candidate cap48, both500ms,width8,komi4. This keeps the previous optimized NNUE cap48 as the direct implementation control; g10 frozen keeps its established cap6. This is not the earlier cap6/cap48 treatment study.

Eight workers with one CPU thread each; games/task/model/source/RNG/elapsed stats saved. Final selection never uses match results. Report win/all, draw-half score rate, point margin and opening-group bootstrap intervals, per-seed/seat, evaluation-entry nodes (not unique states), actual visited depth and p95/max/525ms overshoot. Fixed-work speed is distinct from match NPS and strength. Time checks are retained but kernels/OS scheduling are not preemptible; no hard500ms guarantee is claimed.

New holdout generation, profiling, development and measurement are completed and must not be rerun as recovery. One-shot campaign is `blokus-nnue-integrated.service`; do not restart or edit selected files while active. After computation: run the new audit, summary, archive and decompression/hash verification once. Review stored status before doing any operation.

## Delivery and remaining work

VPN8766 read-only page retains all previous stages and adds current progress. Final match results and whole-game audit are saved. Archive and browser verification receipts accompany the completed stage. The separate seq95 native-control stage continues; see NNUE_NATIVE_CONTROL.md. Model learning updates0. Production8765, g10/gen4, human game DB and main remain untouched. Sources/build receipt and host library snapshots are preserved in `reproduction/`; restore data from archives rather than rerunning campaigns.

Exposed-API diagnostics on the new development set (`components.json`,5warmup31interleaved samples): previous/selected pack11.280/8.480us, unchanged prepared-input policy kernel12.260us; previous/selected evaluator refresh1.630/1.520us and delta+head.950/.900us. Both delta APIs include transition. These small evaluator differences are code-layout/timing effects, not a new evaluator algorithm. Public packing still includes Python State conversion and candidate objects; the selected interior path bypasses both. These microseconds must not be summed or substituted for whole-search timing. Per-state p95 and phase labels are saved.


## Final held-out result (fixed implementation)

Each row is768games in128opening clusters,3seeds and both seats,500ms. Cluster bootstrap10,000resamples retains all seeds/seats; intervals are95%.

| Opponent | W/D/L | Win rate [CI] | Draw-half score [CI] | Mean point margin [CI] |
|---|---:|---:|---:|---:|
| Previous convolution, cap48 |385/30/353|50.13% [48.57,51.69]|52.08% [50.72,53.58]|+0.348 [+0.137,+0.556]|
| g10 frozen, cap6 |309/34/425|40.23% [37.11,43.36]|42.45% [39.39,45.51]|−1.648 [−2.249,−1.046]|

The score-rate interval supports a small gain against the preceding implementation; raw win-rate is not draw-adjusted. It remains worse than g10. Earlier stages used different opening groups, so their g10 percentages are not paired improvement estimates. No model/implementation reselection, training or production adoption.

Against previous convolution, integrated/previous mean action301.208/311.103ms, p95500.032/500.047ms, max503.722/594.543ms;525ms overruns0/10,006 versus159/9,985. Completed actual visited-ply mean7.303 (n8656)/6.886 (n8592), maximum18both. Nominal48completed includes terminal returns and does not mean48actual plies. Evaluation-entry NPS186,373/110,400 reflects different searched paths, distinct from the1.201×same-work benchmark. Policy mean244.864/273.415ms accounts for81.3/87.9%of action time.

Against g10, candidate mean309.641ms, p95500.032ms, max505.048ms,525ms overruns0/9,991; completed actual-ply mean7.248(n8552), max19; NPS187,656. g10 mean341.200ms,p95500.211,max599.157,525ms overruns171/10,058. NNUE policy mean249.479ms remains80.6%of action time. No hard deadline guarantee: one candidate action exceeded505ms and most timed-out actions slightly exceed500ms.

All1,536games replay legally with task/seed/seat/model/source/library/g10/komi checks; known4,360,137states have zero start or poststart overlap.57duplicate trajectory groups remain clustered rather than counted as independent evidence. Audit10.953s. Campaign1,659.256s,8workers×1thread,training0. Full per-seed/seat and timing details in results.json; raw games/source/RNG in the archive. Seq95 uses a newly held-out comparison, not a rerun of these games.
