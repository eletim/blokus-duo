import sys,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from blokus.nnue_quantized import QuantizedEvaluator
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import fast_child
from blokus.engine import State,Move,play,legal_moves
from nnue_speed_measure import measure
R=Path('artifacts/nnue-speed')
assert not (R/'quantization.json').exists();torch.set_num_threads(1);plan=json.loads((R/'plan.json').read_text());out=[]
for seed,row in plan['models'].items():
 net=SparseNet();net.load_state_dict(torch.load(row['path'],map_location='cpu',weights_only=False)['model']);q=QuantizedEvaluator(net);f=IncrementalEvaluator(net);err=[];timings=[];rng=random.Random(751216)
 for row in json.loads((R/'development.json').read_text()):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  acc=q.full(s);err.append(q.value(s,acc)-f(s));timings.append({'phase':row['phase'],'full':measure(lambda:q.full(s)),'head':measure(lambda:q.value(s,acc))})
 for _ in range(8):
  s=State();acc=q.full(s)
  while not s.done:
   qs=legal_moves(s);c=fast_child(s,rng.choice(qs).move if qs else None);acc=q.update(s,c,acc);assert np.array_equal(acc,q.full(c));err.append(q.value(c,acc)-f(c));s=c
 out.append({'seed':seed,'max_abs_point_error':max(map(abs,err)),'mean_abs_point_error':float(np.mean(np.abs(err))),'positions':len(err),'accumulator_int32_bound':q.bound_acc,'head_int64_bound':q.bound_head,'output_int64_bound':q.bound_out,'timings':timings})
(R/'quantization.json').write_text(json.dumps({'scale':4096,'storage':'int16 weights/int32 accumulator/int64 head sums','saturation':'only original clamp[0,1]; weight overflow fails','selected_for_final':False,'rows':out},indent=2));print([(x['seed'],x['max_abs_point_error']) for x in out])
