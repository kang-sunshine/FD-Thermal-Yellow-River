# coding: utf-8
from common_v411 import *
import subprocess,time
def run():
 processes={};handles={};flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
 while len(processes)<3 or any(p.poll() is None for p in processes.values()):
  for end in ['E1','E3','E2']:
   if end not in processes and (OUT/f'V411_{end}_MODELS_COMPLETE.json').exists():
    f=(OUT/f'V411_{end}_INTERPRETATION_EXECUTION.log').open('w',encoding='utf-8');handles[end]=f;processes[end]=subprocess.Popen([sys.executable,'-B','-u',str(OUT/'code/interpret_v411.py'),end],stdout=f,stderr=subprocess.STDOUT,creationflags=flags);print('STARTED_INTERPRETATION',end,flush=True)
  for end,p in processes.items():
   if p.poll() not in [None,0]:raise RuntimeError(f'Interpretation failed {end}, exit{p.returncode}; inspect its log')
  time.sleep(10)
 for f in handles.values():f.close()
 for end in ['E1','E3','E2']:
  with (OUT/f'V411_{end}_DEFICIT_CONTROL_EXECUTION.log').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-B','-u',str(OUT/'code/deficit_control_v411.py'),end],stdout=f,stderr=subprocess.STDOUT,check=True,creationflags=flags)
 for step in ['collect_v411','report_v411']:
  with (OUT/(step+'_EXECUTION.log')).open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-B','-u',str(OUT/'code'/f'{step}.py')],stdout=f,stderr=subprocess.STDOUT,check=True,creationflags=flags)
 js(dict(status='READY_FOR_FINAL_VALIDATION_AND_SEAL'),OUT/'V411_POSTPROCESS_COMPLETE.json');print('POSTPROCESS_COMPLETE_READY_TO_SEAL',flush=True)
if __name__=='__main__':run()
