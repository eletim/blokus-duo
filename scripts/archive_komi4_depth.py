"""Archive only the stopped, audited depth campaign; no computation repeats."""
import hashlib,json,tarfile,time
from pathlib import Path
from scripts.komi4_width8_next import read,write,sha,baseline
R=Path('artifacts/komi4-depth')
def run():
 start=time.monotonic();assert read(R/'status.json')['stage'] in ('computation-complete','deadline-stopped')
 assert read(R/'audit.json')['success'];assert (R/'results.json').exists()
 out=R/'archives';assert not (out/'manifest.json').exists(),'Archives exist: verify, never replace'
 out.mkdir(exist_ok=True);archives={};buckets={}
 for item in read(R/'games-manifest.json'):
  p=Path(item['path']);assert sha(p)==item['sha256'];group=read(p)['task']['group'];buckets.setdefault('games-'+group,[]).append((p,str(p.relative_to(R))))
 for p in sorted((R/'partial').glob('*.json.gz')):buckets.setdefault('partial',[]).append((p,str(p.relative_to(R))))
 buckets['metadata']=[(p,p.name) for p in R.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.py') and p.name!='archive-summary.json']
 buckets['frozen-models']=[(Path(baseline(s)),f'frozen-models/g10-{s}.pt') for s in read(R/'plan.json')['seeds']]
 for name,items in sorted(buckets.items()):
  target=out/(name+'.tar.gz');side=out/(name+'.manifest.json');entries={arc:sha(p) for p,arc in items}
  if target.exists():
   old=read(side);assert old['files']==entries and old['sha256']==sha(target)
  else:
   tmp=target.with_suffix('.tmp')
   with tarfile.open(tmp,'w:gz',compresslevel=3) as tar:
    for p,arc in sorted(items):tar.add(p,arcname=arc)
   assert tmp.stat().st_size<95_000_000;tmp.replace(target);write(side,dict(files=entries,sha256=sha(target)))
  archives[target.name]=dict(sha256=sha(target),bytes=target.stat().st_size,files=len(entries))
 # Large immutable exclusion cache is split byte-for-byte, not regenerated.
 source=R/'forbidden-start-keys.json.gz';chunks=[]
 with source.open('rb') as f:
  i=0
  while data:=f.read(32_000_000):
   name=f'forbidden-start-keys.json.gz.part-{i:03}';p=out/name;digest=hashlib.sha256(data).hexdigest()
   if p.exists():assert sha(p)==digest
   else:p.write_bytes(data)
   chunks.append(dict(name=name,sha256=digest,bytes=len(data)));i+=1
 manifest=dict(archives=archives,split_file=dict(original=source.name,sha256=sha(source),bytes=source.stat().st_size,chunks=chunks))
 write(out/'manifest.json',manifest);write(R/'archive-summary.json',dict(at=time.time(),archives=len(archives),chunk_files=len(chunks),seconds=time.monotonic()-start,manifest_sha256=sha(out/'manifest.json')))
 print('Archived',len(archives),'tar files and',len(chunks),'cache chunks')
if __name__=='__main__':run()
