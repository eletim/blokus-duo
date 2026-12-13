"""One finite initial fit across the three predeclared seeds."""
import fcntl,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from nnue_train import train,split
from nnue_data import ROOT,write

def main():
 ROOT.mkdir(exist_ok=True);lock=(ROOT/'initial.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (ROOT/'initial-complete.json').exists(),'Already complete'
 split();start=time.time()
 write(ROOT/'status.json',{'stage':'initial-cpu-training','generation':0,'new_unique_teacher_games':0,'pid':os.getpid(),'started_at':start,'models_completed':[]})
 with (ROOT/'operations.jsonl').open('a') as f:f.write(json.dumps({'stage':'initial-start','at':start,'pid':os.getpid()})+'\n')
 done=[]
 with ProcessPoolExecutor(max_workers=3) as pool:
  jobs={pool.submit(train,s):s for s in [1751401,1751402,1751403]}
  for job in as_completed(jobs):
   job.result();done.append(jobs[job]);write(ROOT/'status.json',{'stage':'initial-cpu-training','generation':0,'new_unique_teacher_games':0,'pid':os.getpid(),'started_at':start,'models_completed':done})
 result={'stage':'initial-fit-complete','at':time.time(),'wall_seconds':time.time()-start,'models_completed':done,'new_unique_teacher_games':0}
 write(ROOT/'initial-complete.json',result);write(ROOT/'status.json',result)
 with (ROOT/'operations.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
if __name__=='__main__':main()
