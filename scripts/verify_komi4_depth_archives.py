"""Verify every uncompressed archived member and reconstructed cache without overwriting originals."""
import hashlib,tarfile,time
from pathlib import Path
from scripts.komi4_width8_next import read,write,sha
R=Path('artifacts/komi4-depth/archives')
def run():
 assert not (R/'verification.json').exists(),'Verification exists; inspect its manifest hash instead'
 start=time.monotonic();manifest=read(R/'manifest.json');count=0
 for name,v in manifest['archives'].items():
  p=R/name;assert sha(p)==v['sha256'];expected=read(R/name.replace('.tar.gz','.manifest.json'))['files']
  with tarfile.open(p) as tar:
   actual={}
   for m in tar:
    assert m.isfile() and m.name not in actual
    assert not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
    actual[m.name]=hashlib.sha256(tar.extractfile(m).read()).hexdigest()
  assert actual==expected;count+=len(actual)
 full=hashlib.sha256();size=0
 for c in manifest['split_file']['chunks']:
  data=(R/c['name']).read_bytes();assert len(data)==c['bytes'] and hashlib.sha256(data).hexdigest()==c['sha256'];full.update(data);size+=len(data)
 assert full.hexdigest()==manifest['split_file']['sha256'] and size==manifest['split_file']['bytes']
 result=dict(success=True,at=time.time(),archives=len(manifest['archives']),entries=count,cache_reconstructed_bytes=size,manifest_sha256=sha(R/'manifest.json'),seconds=time.monotonic()-start)
 write(R/'verification.json',result);print(result)
if __name__=='__main__':run()
