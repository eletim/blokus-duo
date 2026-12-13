"""Explicit pinned main model. Fail closed on changed weights or inference files."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/'models/g10-frozen'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
 m=json.loads((BUNDLE/'manifest.json').read_text())
 for row in m['models'].values():
  assert sha(BUNDLE/row['margin'])==row['sha256'],'frozen margin changed'
  assert sha(BUNDLE/row['policy'])==row['policy_sha256'],'frozen policy changed'
 for p,h in m['runtime_files'].items():assert sha(ROOT/p)==h,'frozen runtime changed: '+p
 import torch,numpy
 assert torch.__version__==m['dependencies']['torch'] and numpy.__version__==m['dependencies']['numpy'],'dependency versions changed'
 return m

def load(seed=1751401):
 from .ppo_policy import PPOAgent
 from .margin_network import NetworkEvaluator
 m=verify();row=m['models'][str(seed)]
 return PPOAgent(seed,'cpu',checkpoint=BUNDLE/row['policy'],backend='native'),NetworkEvaluator(BUNDLE/row['margin'])

def search(pair,budget=500):
 from .choice_search import ChoiceSearch
 if budget not in (100,500,2000):raise ValueError('g10 budget must be 100/500/2000ms')
 return ChoiceSearch(pair[0],budget,8,6,value_evaluator=pair[1])

def info():
 m=json.loads((BUNDLE/'manifest.json').read_text());row=m['models'][str(m['representative_seed'])]
 return dict(id='g10-frozen',generation=10,name='メイン g10 frozen',seed=1751401,sha256=row['sha256'],policy_sha256=row['policy_sha256'],manifest_sha256=sha(BUNDLE/'manifest.json'),path=str(BUNDLE/row['margin']),width=8,komi=4,unit='points')
