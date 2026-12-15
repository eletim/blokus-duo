"""Independent same-work memory accounting; tracemalloc excludes native malloc."""
import sys,os,json,random,time,resource,tracemalloc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_conv_adapter import ConvPolicy
from blokus.nnue_fused import FusedSearch
from blokus.nnue_integrated import IntegratedSearch
from blokus.nnue_native_control import NativeControlSearch
mode=sys.argv[1];R=Path('artifacts/nnue-native-control');dest=R/('memory-'+mode+'.json');assert not dest.exists();torch.set_num_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});plan=json.load(open(R/'plan.json'))
def rss():return int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
p,_=load(1751401);q=ConvPolicy(p,1);n=SparseNet();n.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n)
if mode=='conv':a=FusedSearch(q,60000,8,6,value_evaluator=ev)
elif mode=='integrated':a=IntegratedSearch(q,60000,8,6,value_evaluator=ev,integration_mode=4)
else:a=NativeControlSearch(q,60000,8,6,value_evaluator=ev,control_mode=3)
q.packer=a.packed_observation;rows=[]
for index in [16,80,144,208]:
 row=json.load(open(R/'development.json'))[index];s=State()
 for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
 if s.done:continue
 before=rss();tracemalloc.start();tracemalloc.reset_peak();a.act(s,random.Random(95));current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
 rows.append(dict(index=index,rss_before=before,rss_after=rss(),python_traced_retained_bytes=current,python_traced_peak_bytes=peak,stats=a.stats))
dest.write_text(json.dumps(dict(mode=mode,rows=rows,maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,note='Fresh independent process each implementation; Python traced excludes malloc native cache and torch. RSS includes model/runtime/allocator retention; not added to traced/native counters. Instrumented search times not speed evidence.'),indent=2))
