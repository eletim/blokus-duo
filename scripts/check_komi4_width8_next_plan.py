from scripts.komi4_width8_next import *
p=read(R/'plan.json');ts=read(R/'tasks.json')
assert p['baseline_generation']==10 and p['cumulative_unique_train_target']==99000
assert len({t['id'] for t in ts})==len(ts)
assert {t['generation'] for t in ts if t['split']=='train'}==set(range(11,21))
for split,n in [('benchmark',1536),('selection',768)]:
 groups=[]
 for g in range(10,21):
  a=[t for t in ts if t['split']==split and t['generation']==g];assert len(a)==n
  groups.append({(t['group'],t['seed'],t['seat'],t['opponent'],t['prefix_seed']) for t in a})
 assert all(x==groups[0] for x in groups)
for s in SEEDS:
 assert sha(baseline(s))==sha(PRIOR/f'models/g10-{s}.pt')
print('Frozen plan, 3 source hashes, unique task IDs and identical 11 evaluation allocations passed')
