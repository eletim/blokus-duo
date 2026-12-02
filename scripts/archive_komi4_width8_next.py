"""Preserve audited continuation campaign; existing archives are checked, never replaced."""
import hashlib,json,tarfile,time
from pathlib import Path
R=Path('artifacts/komi4-width8-next')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 start=time.monotonic();read=lambda p:json.loads(p.read_text())
 assert read(R/'status.json')['stage']=='computation-complete'
 assert read(R/'audit.json')['success'] and read(R/'results.json')['complete']
 saved=read(R/'game-manifest.json');buckets={}
 for name,digest in saved.items():
  p=R/'games'/name;assert sha(p)==digest
  group=name.rsplit('-',4)[0];buckets.setdefault('games-'+group,[]).append(p)
 for folder in ['models','features','training']:
  for p in (R/folder).iterdir():
   if p.is_file():buckets.setdefault(folder+'-'+(p.stem if folder=='features' else p.name.split('.')[0].split('-')[0]),[]).append(p)
 buckets['metadata']=[p for p in R.glob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.gz','.sha256']]
 out=R/'archives';out.mkdir(exist_ok=True);manifest={}
 for name,paths in sorted(buckets.items()):
  target=out/(name+'.tar.gz');side=out/(name+'.manifest.json');entries={str(p.relative_to(R)):sha(p) for p in sorted(paths)}
  if target.exists():
   old=read(side);assert old['files']==entries and old['sha256']==sha(target)
  else:
   tmp=target.with_suffix('.tmp')
   with tarfile.open(tmp,'w:gz',compresslevel=3) as t:
    for p in sorted(paths):t.add(p,arcname=str(p.relative_to(R)))
   assert tmp.stat().st_size<100_000_000,(name,tmp.stat().st_size)
   tmp.replace(target);side.write_text(json.dumps(dict(files=entries,sha256=sha(target)),indent=2))
  manifest[target.name]=dict(sha256=sha(target),files=len(entries),bytes=target.stat().st_size)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(dict(archives=len(manifest),seconds=time.monotonic()-start)))
if __name__=='__main__':run()
