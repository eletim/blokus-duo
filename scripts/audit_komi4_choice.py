"""Final saved-artifact audit. Never generates games, trains, or selects models."""
import collections
import hashlib
import json
import time
from pathlib import Path
import torch
from blokus.engine import State, Move, play, legal_moves, SIZES
from scripts.komi4_trend import read, write, sha, state_hash

R=Path('artifacts/komi4-choice')


def run():
    started=time.monotonic()
    if read(R/'status.json')['stage']!='computation-complete':
        raise SystemExit('Computation incomplete: final audit deferred')
    torch.set_num_threads(1)
    plan=read(R/'plan.json');assert sha(R/'tasks.json')==plan['tasks_sha256']
    selection=read(R/'selection.json');chosen=selection['chosen']
    configs=[f'{m}-w{w}' for m in ['margin',chosen] for w in [4,8,16]]
    tasks={t['id']:t for t in read(R/'tasks.json') if t['split'] not in ['final','standard'] or t['config'] in configs}
    paths={p.name[:-8]:p for p in (R/'games').glob('*.json.gz')}
    assert paths.keys()==tasks.keys(), 'Missing or unexpected saved games'
    sources=read(R/'source-data.json');train_keys=set();traces=[]
    for source in sources['sources']:
        p=Path(source['path']);assert sha(p)==source['sha256']
        meta=read(p.with_suffix('.json'));train_keys.update(meta['keys']);traces.extend(meta['traces'])
    assert len(traces)==len(set(traces))==33000
    val=set(read(R/'features/validation.json')['keys'])
    test=set(read(R/'features/test.json')['keys'])
    assert not train_keys&val and not train_keys&test and not val&test
    known=set(read(R/'historical-evaluation-keys.json.gz'))
    assert not known&val and not known&test
    models={}
    for seed,model in plan['source_models'].items():
        assert sha(Path(model['checkpoint']))==model['sha256']
    for p in sorted((R/'models').glob('*.pt')):
        ck=torch.load(p,map_location='cpu',weights_only=False)
        assert ck['komi']==4 and all(torch.isfinite(v).all() for v in ck['model'].values())
        if p.stem.endswith('-last'):
            assert all(k in ck for k in ['optimizer','scheduler','rng','torch_rng','cuda_rng'])
        else:
            report=read(R/'training'/(p.stem+'.json'));assert sha(p)==report['sha256']
            best=float('inf');epoch=None
            for h in report['history']:
                if h['validation']['objective']<best-1e-5:best=h['validation']['objective'];epoch=h['epoch']
            assert ck['epoch']==epoch and ck['validation']['objective']==best
        models[p.name]=dict(sha256=sha(p),epoch=ck['epoch'])
    assert len(models)==12
    prefixes={};counts=collections.Counter();scores=collections.defaultdict(list)
    shared={};standard_known={};manifest={};eval_keys=collections.defaultdict(set)
    for ident,p in sorted(paths.items()):
        d=read(p);t=tasks[ident];assert d['task']==t
        family=t['config'].split('-w')[0]
        expected=(plan['source_models'][str(t['seed'])]['sha256'] if family=='margin'
                  else models[f'{family}-{t["seed"]}.pt']['sha256'])
        assert d['model_sha256']==expected
        assert prefixes.setdefault(t['group'],d['prefix'])==d['prefix']
        assert d['moves'][:len(d['prefix'])]==d['prefix']
        s=State();hits=collections.Counter()
        for ply,m in enumerate(d['moves']):
            if ply>=len(d['prefix']) and t['split'] in ['validation-match','final','standard']:
                key=state_hash(s);eval_keys[t['split']].add(key)
                for name,keys in [('train',train_keys),('prediction-validation',val),('prediction-test',test),('known-evaluation',known)]:
                    if key in keys:hits[name]+=1
            if m is None:assert not legal_moves(s), 'Illegal pass'
            play(s,Move(*m) if m is not None else None,validate=m is not None)
        assert s.done and d['scores']==[s.score(i) for i in [0,1]]
        assert d['adjusted_first_margin']==s.score(0)-s.score(1)-4
        assert d['remaining']==[sum(SIZES[i] for i in range(21) if s.remaining[seat]>>i&1) for seat in [0,1]]
        assert d['trace_sha256']==hashlib.sha256(json.dumps(d['moves']).encode()).hexdigest()
        if t['split']=='standard' and hits.get('known-evaluation'):
            standard_known[ident]=hits.pop('known-evaluation')
        if hits:shared[ident]=dict(hits)
        counts[t['split']]+=1;manifest[p.name]=sha(p)
        if t['split']=='validation-match':
            margin=d['adjusted_first_margin']*(1 if t['seat']==0 else -1)
            scores[t['config']].append(1 if margin>0 else .5 if margin==0 else 0)
    means={c:sum(v)/len(v) for c,v in scores.items()}
    assert means==selection['scores']
    assert chosen==max(['dual025','dual100'],key=lambda c:(sum(means[c+f'-w{w}'] for w in [4,8,16]),c=='dual025'))
    assert counts==dict(validation=512,test=512,**{'validation-match':6912,'final':9216,'standard':72})
    intersection=len(eval_keys['validation-match']&eval_keys['final'])
    result=dict(audit_wall_seconds=time.monotonic()-started,counts=dict(counts),models=models,
                reused_unique_training_games=33000,source_positions=sources['positions'],
                evaluation_shared_states=shared,validation_match_final_shared_states=intersection,
                standard_known_evaluation_overlap=standard_known,
                standard_evidence='Known initial-board diagnostic, NOT unknown held-out evidence. Shared historical evaluation states retained; no train/prediction-validation/test overlap allowed.',
                meaning='Full legal replay and score/komi checks. State intersections examined after each saved prefix; universal empty initial state is not an independent sample.')
    write(R/'game-manifest.json',manifest);write(R/'audit.json',result)
    print(json.dumps(dict(counts=dict(counts),shared_games=len(shared),validation_final_shared=intersection)))
    assert not shared and not intersection, 'Investigate and report state intersections before claiming held-out evidence'


if __name__=='__main__':run()
