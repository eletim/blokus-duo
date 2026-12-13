import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import nnue_campaign as campaign
from nnue_data import read

def test_extract_duplicate_pairs_and_targets(tmp_path,monkeypatch):
 source=Path('artifacts/cpu-nnue')
 paths=[str(source/f'probe-game-{i}.json.gz') for i in range(2)]
 # Probe games are not real teachers; isolated test output only.
 import gzip
 for i,p in enumerate(paths):
  d=read(p);d['task']['group']='test-pair';d['task']['prefix']=[]
  out=tmp_path/f'{i}.json.gz'
  with gzip.open(out,'wt') as f:json.dump(d,f)
  paths[i]=str(out)
 monkeypatch.setattr(campaign,'ROOT',tmp_path)
 keys,traces,accepted=campaign.extract(paths,set(),set(),'test',2)
 assert len(traces)==len(accepted)==2 and keys
 a=np.load(tmp_path/'test.npz');assert len(a['x'])==len(keys);assert a['x'].shape[1]==483
 _,_,accepted=campaign.extract(paths,set(),traces,'excluded')
 assert accepted==[]
