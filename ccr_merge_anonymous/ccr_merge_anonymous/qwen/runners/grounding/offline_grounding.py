import os,runpy,socket,sys
from pathlib import Path
base=Path(os.environ['CCR_WORKSPACE']).resolve(); original=Path(__file__).resolve().parent; cache=Path(os.environ['CCR_NEW_MAP_CACHE'])
from safety_guard import install_guard
install_guard(Path(os.environ['CCR_TRIAL_ROOT']),cache)
cache.resolve().relative_to(Path(os.environ['CCR_TRIAL_ROOT']).resolve())
cache.mkdir(parents=True,exist_ok=False)
os.environ['TMPDIR']=str(cache)
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
for k in list(os.environ):
 if k in ('FORCE_LOCAL','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT') or 'API_KEY' in k.upper() or k.upper().endswith('_TOKEN'):os.environ.pop(k,None)
def protected(path):
 try:p=os.path.abspath(os.fsdecode(path))
 except TypeError:return False
 return any(p==str(base/d) or p.startswith(str(base/d)+'/') for d in ('LMUData','hf_cache'))
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  path=os.fsdecode(args[0]); name=os.path.basename(path)
  if name=='.env' or name.startswith('.env.'):raise PermissionError('environment file access blocked')
  mode=args[1] if len(args)>1 else None; flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  if protected(path) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):raise PermissionError('old data write blocked')
 if event in ('os.remove','os.rmdir') and args and protected(args[0]):raise PermissionError('old data mutation blocked')
 if event=='os.mkdir' and args and protected(args[0]) and not os.path.isdir(args[0]):raise PermissionError('old data directory creation blocked')
 if event=='os.rename' and (protected(args[0]) or protected(args[1])):raise PermissionError('old data rename blocked')
 if event=='subprocess.Popen' and os.path.basename(os.fsdecode(args[0]))=='git':raise PermissionError('git disabled')
sys.addaudithook(audit)
old_connect=socket.socket.connect;old_connect_ex=socket.socket.connect_ex
def connect(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6):raise OSError('network disabled')
 return old_connect(self,address)
def connect_ex(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6):raise OSError('network disabled')
 return old_connect_ex(self,address)
def no_dns(*a,**kw):raise OSError('network disabled')
socket.socket.connect=connect;socket.socket.connect_ex=connect_ex;socket.getaddrinfo=no_dns
import dotenv
dotenv.dotenv_values=lambda *a,**kw:{}
dotenv.load_dotenv=lambda *a,**kw:False
# Initialize CUDA before the original LMMS import group, per same-GPU probe.
import torch
torch.cuda.init()
import datasets
native_cache_path=datasets.Dataset._get_cache_file_path
import itertools
cache_sequence=itertools.count()
def isolated_cache_path(self,fingerprint):
 old=Path(native_cache_path(self,fingerprint))
 if protected(old) and old.is_file() and not old.is_symlink():return str(old)
 # Candidate task/ID and attempt are already unique parent directories.
 return str(cache/('cache-'+fingerprint+'-rank0-pid'+str(os.getpid())+'-'+str(next(cache_sequence))+'.arrow'))
datasets.Dataset._get_cache_file_path=isolated_cache_path
sys.path.insert(0,str(original))
sys.path.insert(0,str(base/'MLLMerging/lmms-eval'))
from metadata_fix import install as install_metadata_fix
install_metadata_fix()
ns=runpy.run_path(str(original/'native_final_runner_v2.py'))
ns['main'].__globals__['load_judge_environment']=lambda base:False
from runtime_guard import install
install(ns)
ns['main']()
