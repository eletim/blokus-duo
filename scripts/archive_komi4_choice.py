"""Archive audited saved results without repeating any computation."""
import hashlib,json,tarfile
from pathlib import Path
R=Path('artifacts/komi4-choice')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def run():
    if read(R/'status.json')['stage']!='computation-complete':
        raise SystemExit('Computation incomplete: archive deferred')
    audit=read(R/'audit.json')
    assert not audit['evaluation_shared_states'] and not audit['validation_match_final_shared_states']
    assert read(R/'results.json')['complete']
    saved=read(R/'game-manifest.json');assert len(saved)==17224
    buckets={}
    for name,digest in saved.items():
        p=R/'games'/name;assert sha(p)==digest
        # split/model/width prefix, followed by numeric opening index
        group=name.rsplit('-',4)[0]
        buckets.setdefault('games-'+group,[]).append(p)
    buckets['metadata']=[p for p in R.glob('*.json')]+[R/'operations.jsonl']+list((R/'training').glob('*.json'))
    buckets['features']=[p for p in (R/'features').glob('*') if p.is_file()]
    buckets['historical-exclusion']=[R/'historical-evaluation-keys.json.gz']
    out=R/'archives';out.mkdir(exist_ok=True)
    manifest={}
    for name,paths in sorted(buckets.items()):
        target=out/(name+'.tar.gz');entries={str(p.relative_to(R)):sha(p) for p in sorted(paths)}
        sidecar=out/(name+'.manifest.json')
        if target.exists():
            old=read(sidecar)
            assert old['files']==entries and old['sha256']==sha(target), 'Existing archive changed; investigate'
        else:
            temporary=target.with_suffix('.gz.tmp')
            with tarfile.open(temporary,'w:gz') as tar:
                for p in sorted(paths):tar.add(p,arcname=str(p.relative_to(R)))
            assert temporary.stat().st_size<100_000_000
            temporary.replace(target)
            sidecar.write_text(json.dumps(dict(files=entries,sha256=sha(target)),indent=2))
        manifest[target.name]=dict(sha256=sha(target),bytes=target.stat().st_size,files=len(entries))
    # The existing 12-checkpoint archive is preserved, not reconstructed.
    trained=out/'trained-models.tar.gz';assert trained.exists()
    manifest[trained.name]=dict(sha256=sha(trained),bytes=trained.stat().st_size,files=12)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(archives=len(manifest),bytes=sum(v['bytes'] for v in manifest.values()))))
if __name__=='__main__':run()
