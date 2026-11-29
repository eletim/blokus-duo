"""Evaluate fixed models on held-out predictions; never select or train."""
from pathlib import Path
import time
import numpy as np
import torch
from scripts.komi4_scale import read,write,predict,details
from blokus.margin_network import NetworkEvaluator
from blokus.choice_network import ChoiceEvaluator
R=Path('artifacts/komi4-choice')

def run():
    start=time.monotonic();torch.set_num_threads(1)
    selection=read(R/'selection.json') # Required: configuration fixed before test.
    plan=read(R/'plan.json');data=dict(np.load(R/'features/test.npz'))
    groups=np.unique(data['group']);indices=[np.flatnonzero(data['group']==g) for g in groups]
    draws=np.random.default_rng(20261130).integers(0,len(groups),(4000,len(groups)))
    def aggregate(values):return np.array([np.average(values[ix],weights=data['w'][ix]) for ix in indices])
    def interval(values):return np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist()
    models={}
    for seed in plan['seeds']:
        base=NetworkEvaluator(plan['source_models'][str(seed)]['checkpoint']).model
        model=ChoiceEvaluator(R/f'models/{selection["chosen"]}-{seed}.pt').model
        old=predict(base,data,'cpu');new=predict(model,data,'cpu')
        errors=new-data['y'];mae=aggregate(abs(errors));bias=aggregate(errors)
        delta=mae-aggregate(abs(old-data['y']))
        models[str(seed)]=dict(baseline=details(data,old),selected=details(data,new),
            mae_ci95=interval(mae),bias_ci95=interval(bias),
            paired_mae_difference=dict(mean=float(delta.mean()),ci95=interval(delta)))
    out=dict(groups=len(groups),positions=len(data['y']),selected=selection['chosen'],
             models=models,bootstrap_replicates=4000,wall_seconds=time.monotonic()-start,
             meaning='Fixed mixed-policy terminal outcomes, not optimal-play truth. Negative paired MAE difference favors the dual model. Prediction accuracy is separate from playing strength; no retraining or model selection uses these results.')
    write(R/'prediction-intervals.json',out)
    print({s:m['paired_mae_difference'] for s,m in models.items()})
if __name__=='__main__':run()
