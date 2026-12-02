"""Finalize existing audited g11–20 continuation results without generating or training."""
import json,time
from pathlib import Path
from scripts.summarize_komi4_scale import read,row,summarize
from scripts.trend_paired_intervals import paired
R=Path('artifacts/komi4-width8-next')
def run():
 assert read(R/'audit.json')['success']
 assert read(R/'status.json')['stage']=='computation-complete'
 def rows(split):return [row(read(p)) for p in sorted((R/'games').glob(split+'-g10-*.json.gz'))]
 current=rows('final');base=rows('final-baseline');assert len(current)==len(base)==1536
 out=dict(complete=True,at=time.time(),selection=read(R/'selection.json'),audit='audit.json',opponents={})
 for opp in ['gen4','prior']:
  a=[r for r in current if r['opponent']==opp];b=[r for r in base if r['opponent']==opp]
  out['opponents'][opp]=dict(selected=summarize(a),baseline=summarize(b),paired=paired(b,a),seats={str(s):summarize([r for r in a if r['seat']==s]) for s in [0,1]},seeds={str(s):summarize([r for r in a if r['seed']==s]) for s in [1751401,1751402,1751403]})
 out['standard_diagnostic']=[read(p) for p in (R/'games').glob('standard*-g10-*.json.gz')]
 out['meaning']='Independent diversified final after fixed selection. Selected generation is g10, identical to baseline: paired differences reflect repeated execution, not additional learning effects. Standard initial-board repetitions are known diagnostics, not independent evidence. No reselection.'
 out['learning']=read(R/'learning-progress.json');out['prediction']=read(R/'prediction-test.json')
 (R/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
 print(json.dumps(out['opponents'],ensure_ascii=False))
if __name__=='__main__':run()
