import builtins, os, runpy, socket, sys
from pathlib import Path
BASE=Path(os.environ['CCR_WORKSPACE']).resolve()
SRC=Path(__file__).resolve().parent
PROJECT=BASE/'MLLMerging/VLMEvalKit'
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
os.environ.pop('FORCE_LOCAL',None)
for k in list(os.environ):
 if ('API_KEY' in k.upper() or k.upper().endswith('_TOKEN')): os.environ.pop(k,None)
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  path=os.fsdecode(args[0]); name=os.path.basename(path)
  if name=='.env' or name.startswith('.env.'): raise PermissionError('environment file access blocked')
  absolute=os.path.abspath(path)
  mode=args[1] if len(args)>1 else None
  flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  if (absolute==str(BASE/'LMUData') or absolute.startswith(str(BASE/'LMUData')+'/')) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
   raise PermissionError('original dataset write blocked')
 if event=='subprocess.Popen' and os.path.basename(os.fsdecode(args[0]))=='git': raise PermissionError('git disabled')
sys.addaudithook(audit)
_orig_connect=socket.socket.connect
_orig_connect_ex=socket.socket.connect_ex
def connect(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6): raise OSError('network disabled for evaluation')
 return _orig_connect(self,address)
def connect_ex(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6): raise OSError('network disabled for evaluation')
 return _orig_connect_ex(self,address)
def no_dns(*a,**kw): raise OSError('network disabled for evaluation')
socket.socket.connect=connect; socket.socket.connect_ex=connect_ex; socket.getaddrinfo=no_dns
import dotenv
dotenv.dotenv_values=lambda *a,**kw: {}
dotenv.load_dotenv=lambda *a,**kw: False
sys.path.insert(0,str(PROJECT)); sys.path.insert(0,str(SRC))
import vlmeval.smp
vlmeval.smp.githash=lambda *a,**kw:'nogit'
vlmeval.smp.load_env=lambda *a,**kw:None
import vlmeval
vlmeval.load_env=lambda *a,**kw:None
ns=runpy.run_path(str(SRC/'native_final_runner_v2.py'))
ns['main'].__globals__['load_judge_environment']=lambda base:False
from runtime_guard import install
install(ns)
ns['main']()
