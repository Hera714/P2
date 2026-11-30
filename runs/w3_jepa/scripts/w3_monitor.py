import os,time,json,subprocess,psutil
pid=10947
out='/autodl-fs/data/data/IN-WM/runs/week3/lewm/resources.jsonl'
with open(out,'a') as f:
 while psutil.pid_exists(pid):
  try:
   p=psutil.Process(pid); processes=[p]+p.children(recursive=True)
   rows=[]
   for q in processes:
    try:
     io=q.io_counters(); rows.append({'pid':q.pid,'rss':q.memory_info().rss,'cpu_seconds':sum(q.cpu_times()[:2]),'read_bytes':io.read_bytes,'write_bytes':io.write_bytes})
    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
   gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
   f.write(json.dumps({'time':time.time(),'gpu':gpu,'processes':rows})+'\n');f.flush()
   if p.status()==psutil.STATUS_ZOMBIE: break
  except psutil.NoSuchProcess: break
  time.sleep(5)
