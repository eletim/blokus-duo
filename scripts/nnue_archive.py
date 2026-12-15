"""Archive complete NNUE research without retraining or replaying matches."""
import hashlib,json,tarfile,time
from pathlib import Path
from nnue_data import ROOT,read,write,sha
CHUNK=32_000_000

def archive():
 assert read(ROOT/'status.json')['stage']=='computation-complete'
 assert read(ROOT/'audit.json')['success'] and (ROOT/'results.json').exists()
 out=ROOT/'archives';assert not out.exists(),'Archives exist: inspect, do not overwrite'
 start=time.perf_counter();out.mkdir();manifest={'archives':[],'split_files':[]};batch=[];size=0
 def flush():
  if not batch:return
  p=out/f'bundle-{len(manifest["archives"]):03}.tar.gz';entries={str(q.relative_to(ROOT)):sha(q) for q in batch}
  with tarfile.open(p,'w:gz',compresslevel=3) as tar:
   for q in batch:tar.add(q,arcname=str(q.relative_to(ROOT)),recursive=False)
  manifest['archives'].append({'name':p.name,'sha256':sha(p),'entries':entries,'bytes':p.stat().st_size});batch.clear()
 for p in sorted(ROOT.rglob('*')):
  if not p.is_file() or out in p.parents or p.suffix=='.lock' or p.name=='.gitignore':continue
  n=p.stat().st_size
  if n>CHUNK:
   flush();size=0;parts=[]
   with p.open('rb') as f:
    while data:=f.read(CHUNK):
     q=out/f'large-{len(manifest["split_files"]):03}-{len(parts):03}.part';q.write_bytes(data);parts.append({'name':q.name,'sha256':sha(q),'bytes':len(data)})
   manifest['split_files'].append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':n,'parts':parts})
  else:
   if size+n>CHUNK:flush();size=0
   batch.append(p);size+=n
 flush();write(out/'manifest.json',manifest);write(ROOT/'archive-summary.json',{'seconds':time.perf_counter()-start,'bundles':len(manifest['archives']),'large_files':len(manifest['split_files']),'manifest_sha256':sha(out/'manifest.json')})

def verify():
 target=ROOT/'archive-verification.json';assert not target.exists(),'Verification already saved'
 start=time.perf_counter();out=ROOT/'archives';m=read(out/'manifest.json');entries=0
 for bundle in m['archives']:
  p=out/bundle['name'];assert sha(p)==bundle['sha256'];seen=set()
  with tarfile.open(p,'r:gz') as tar:
   for member in tar:
    assert member.isfile() and member.name in bundle['entries'];h=hashlib.sha256()
    with tar.extractfile(member) as f:
     while data:=f.read(1048576):h.update(data)
    assert h.hexdigest()==bundle['entries'][member.name]==sha(ROOT/member.name)
    assert member.name not in seen;seen.add(member.name);entries+=1
  assert seen==set(bundle['entries'])
 for large in m['split_files']:
  h=hashlib.sha256();n=0
  for part in large['parts']:
   p=out/part['name'];assert sha(p)==part['sha256'];data=p.read_bytes();h.update(data);n+=len(data)
  assert n==large['bytes'] and h.hexdigest()==large['sha256']==sha(ROOT/large['path']);entries+=1
 write(target,{'success':True,'entries':entries,'seconds':time.perf_counter()-start,'method':'stream tar decompression and bytewise split concatenation hashes vs originals; no training or games executed'})
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['archive','verify']);a=p.parse_args()
 archive() if a.action=='archive' else verify()
