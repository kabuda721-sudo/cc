import hashlib,json,os,runpy,socket,sys
from pathlib import Path
base=Path(os.environ['CCR_WORKSPACE']).resolve(); project=base/'MLLMerging/VLMEvalKit'; root=Path(__file__).parent
task,model,work=sys.argv[1:4]; work=Path(work)
expected={'MathVista_MINI':('merge_cap_v78',str(base/'MLLMerging/merged_models/qwen2vl_7b_capmerge_v78_k_breadcrumb'),1000),'MathVision_MINI':('merge_cap_v59',str(base/'MLLMerging/merged_models/qwen2vl_7b_capmerge_v59_geo_l00_l01_attn'),304)}
if task not in expected or model!=expected[task][0]: raise ValueError('unexpected task/registry')
os.environ.update(LMUData=str(base/'LMUData'),HF_HOME=str(base/'hf_cache'),HF_DATASETS_CACHE=str(base/'hf_cache/datasets'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
for k in list(os.environ):
 if k in ('FORCE_LOCAL','MMEVAL_ROOT','RANK','LOCAL_RANK','WORLD_SIZE') or 'API_KEY' in k.upper() or k.upper().endswith('_TOKEN'): os.environ.pop(k,None)
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  path=os.fsdecode(args[0]); name=os.path.basename(path)
  if name=='.env' or name.startswith('.env.'): raise PermissionError('environment file access blocked')
  absolute=os.path.abspath(path); mode=args[1] if len(args)>1 else None; flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  if (absolute==str(base/'LMUData') or absolute.startswith(str(base/'LMUData')+'/')) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)): raise PermissionError('original dataset write blocked')
 if event=='subprocess.Popen' and os.path.basename(os.fsdecode(args[0]))=='git': raise PermissionError('git disabled')
sys.addaudithook(audit)
old_connect=socket.socket.connect; old_connect_ex=socket.socket.connect_ex
def connect(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6): raise OSError('network disabled')
 return old_connect(self,address)
def connect_ex(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6): raise OSError('network disabled')
 return old_connect_ex(self,address)
def no_dns(*a,**kw): raise OSError('network disabled')
socket.socket.connect=connect; socket.socket.connect_ex=connect_ex; socket.getaddrinfo=no_dns
import dotenv
dotenv.dotenv_values=lambda *a,**kw:{}
dotenv.load_dotenv=lambda *a,**kw:False
sys.path.insert(0,str(project))
import vlmeval.smp
vlmeval.smp.githash=lambda *a,**kw:'nogit'
vlmeval.smp.load_env=lambda *a,**kw:None
import vlmeval
vlmeval.load_env=lambda *a,**kw:None
from functools import partial
from vlmeval.config import supported_VLM
from vlmeval.vlm.qwen2_vl.model import Qwen2VLChat
# Recreate the recorded registration with the local checkpoint path.
supported_VLM[model] = partial(Qwen2VLChat, model_path=expected[task][1],
                               min_pixels=256*28*28, max_pixels=1280*28*28)
# Only the native rank-0 temporary pickle in this fresh output is retained.
old_remove=os.remove
def remove(path,*args,**kwargs):
 p=Path(os.path.abspath(os.fsdecode(path)))
 if p.name=='01_'+task+'.pkl' and p.is_relative_to(work):
  print('Retained native temporary prediction pickle',flush=True); return
 return old_remove(path,*args,**kwargs)
os.remove=remove
os.chdir(project)
sys.argv=[str(project/'run.py'),'--data',task,'--model',model,'--work-dir',str(work),'--mode','infer']
runpy.run_path(str(project/'run.py'),run_name='__main__')
import pandas as pd
files=list((work/model).glob('*/'+model+'_'+task+'.xlsx'))
if len(files)!=1: raise RuntimeError('missing or ambiguous native xlsx')
pred=pd.read_excel(files[0]); src=pd.read_csv(base/'LMUData'/f'{task}.tsv',sep='\t',usecols=['index'])
if len(pred)!=expected[task][2] or pred['index'].duplicated().any() or set(pred['index'].map(str))!=set(src['index'].map(str)): raise ValueError('inference count or indices differ')
errors=('Failed to obtain answer via API','API failed','CUDA out of memory')
if pred['prediction'].astype(str).map(lambda x:any(e in x for e in errors)).any(): raise ValueError('infrastructure error in predictions')
h=hashlib.sha256()
with files[0].open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
meta={'state':'inference_complete_scoring_pending','task':task,'model_registry':model,'count':len(pred),'unique_indices':int(pred['index'].nunique()),'prediction_file':str(files[0]),'prediction_sha256':h.hexdigest(),'scored':False}
with (work.parent/'inference_complete_scoring_pending.json').open('x') as f: json.dump(meta,f,indent=2); f.write('\n')
print('INFERENCE_COMPLETE_SCORING_PENDING',task,'count',len(pred),flush=True)
