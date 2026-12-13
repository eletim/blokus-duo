import hashlib,json,tarfile,time
from pathlib import Path
r=Path('artifacts/komi4-width8-next/archives');start=time.monotonic();manifest=json.loads((r/'manifest.json').read_text());count=0
for name,v in manifest.items():
 p=r/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']
 entries=json.loads(p.with_name(name.replace('.tar.gz','.manifest.json')).read_text())['files']
 with tarfile.open(p) as tar:
  actual={m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar if m.isfile()}
 assert actual==entries;count+=len(actual)
out=dict(success=True,archives=len(manifest),entries=count,seconds=time.monotonic()-start)
(r/'verification.json').write_text(json.dumps(out,indent=2));print(out)
