"""Isolated full ChartQA pilot; upstream files and checkpoints stay unchanged."""
import os,sys,json,hashlib,time,argparse,importlib.util,fcntl,subprocess,traceback
from pathlib import Path
from runtime_paths import CACHE, DATA, KIT, LOCKS, MATHVISTA_CHECKPOINT, MODEL, OUTPUT, frozen_preflight, native_factory, task_pins
P=Path(__file__).resolve().parent
E=KIT

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8388608),b''):h.update(x)
    return h.hexdigest()
def save(path,value):
    with open(path,'x') as f:json.dump(value,f,indent=2)

TASKS={'MathVista_MINI':(1000,'merged_model_lambda05','ccr_v4_internvl_math_l05_allmerge'),'MathVision_MINI':(304,'merged_model_lambda03','ccr_v4_internvl_geo_l03_attn_l0_3')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['anchor','old_ccr']+[s+v for s in ('attn','mlp','all') for v in ('025','050','075','100')],required=True);ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--attempt',required=True);ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--share-gpu',action='store_true');ap.add_argument('--dataset',choices=list(TASKS),required=True);args=ap.parse_args()
    count,capability,original_registration=TASKS[args.dataset]
    if not args.attempt.replace('_','').isalnum():raise ValueError('invalid attempt')
    out=OUTPUT/'math_infer_v5'/args.dataset/args.attempt;out.mkdir(parents=True,exist_ok=False)
    code=1
    try:
        lockdir=LOCKS;lockdir.mkdir(parents=True,exist_ok=True)
        gpu=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        own=[row.split(',') for row in processes.splitlines() if row.strip() and row.split(',')[0].strip()==gpu[0].strip()]
        if args.share_gpu:
            lock=open(lockdir/f'gpu{args.gpu}_share.lock','a');fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            for row in own:
                pid=int(row[1]);assert os.stat(f'/proc/{pid}').st_uid==os.getuid(),'foreign process on GPU'
            assert len(own)<6,'too many co-tenants'
        else:
            lock=open(lockdir/f'gpu{args.gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if int(gpu[1].strip())>100:raise RuntimeError('GPU not idle')
            if own:raise RuntimeError('GPU has compute process')
        import shutil
        free_bytes=shutil.disk_usage(out).free
        if free_bytes<8*1024**3:raise RuntimeError('disk reserve below 8 GiB')
        os.environ.update(HF_HOME=str(CACHE),HF_HUB_CACHE=str(CACHE),CUDA_VISIBLE_DEVICES=str(args.gpu),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LMUData=str(DATA))
        for key in ('MMEVAL_ROOT','USE_COT','AUTO_SPLIT','EVAL_PROXY'):os.environ.pop(key,None)
        sys.path.insert(0,str(E));os.chdir(E)
        import dotenv
        dotenv.load_dotenv=lambda *a,**k:False
        dotenv.dotenv_values=lambda *a,**k:{}
        import vlmeval.config as cfg
        import vlmeval.smp as smp
        smp.load_env=lambda *a,**k:None
        import pandas as pd
        from internvl_apply_v1 import apply_route
        frozen=frozen_preflight()
        for path,digest in frozen['sha256'].items():
            if sha(path)!=digest:raise RuntimeError('frozen source changed: '+path)
        donor=Path(frozen['anchor_registration']['model_path']).parent/capability/'model.safetensors'
        pins=dict(frozen['sha256']);pins[str(donor)]=sha(donor)
        for name in ('internvl_residual_v1.py','internvl_apply_v1.py','infer_math.py'):pins[str(P/name)]=sha(P/name)
        source=DATA/(args.dataset+'.tsv');data=pd.read_csv(source,sep='\t');assert len(data)==count and data['index'].is_unique
        pins[str(source)]=sha(source)
        factory=native_factory(MODEL/(('ccr_v4_models/'+original_registration) if args.arm=='old_ccr' and original_registration.startswith('ccr_v4_') else 'merged_model_name'))
        if args.dataset == 'MathVista_MINI' and args.arm == 'old_ccr':
            factory = native_factory(MATHVISTA_CHECKPOINT)
        selected_model=Path(factory.keywords['model_path'])/'model.safetensors'
        pins[str(selected_model)]=sha(selected_model)
        assert all(pins.get(k)==h for k,h in task_pins(args.dataset).items()), 'selected task pin mismatch'
        save(out/'launch.json',{'pid':os.getpid(),'time':time.time(),'arm':args.arm,'gpu':args.gpu,'uuid':gpu[0],'source_sha256':pins,'count':len(data),'registration':factory.keywords,'resource_gate':{'free_bytes':free_bytes,'memory_used_mib':int(gpu[1]),'compute_processes_on_target':len(own)},'dataset':args.dataset,'capability':capability,'preflight_only':args.preflight_only,'share_gpu':args.share_gpu})
        if args.preflight_only:
            save(out/'preflight_passed.json',{'passed':True});code=0;return
        # Retain native temporary predictions that inference normally removes.
        original_remove=os.remove
        def retain_prediction(path,*a,**kw):
            q=Path(path).resolve()
            if q.is_relative_to(out) and q.suffix=='.pkl':return
            return original_remove(path,*a,**kw)
        os.remove=retain_prediction
        # Prevent accidental network downloads and Git subprocesses during native inference.
        def audit(event,values):
            if event=='socket.connect':raise PermissionError('offline inference')
            if event=='subprocess.Popen':
                exe=str(values[0]);argv=values[1]
                if Path(exe).name=='git' or (isinstance(argv,(list,tuple)) and argv and Path(str(argv[0])).name=='git'):raise PermissionError('Git disabled')
        sys.addaudithook(audit)
        calls=[]
        def construct(**kwargs):
            if calls:raise RuntimeError('duplicate model construction')
            model=factory(**kwargs);calls.append(True)
            assert model.kwargs=={'do_sample':False,'max_new_tokens':4096,'top_p':None},model.kwargs
            if args.arm not in ('anchor','old_ccr'):
                activity=apply_route(model.model,Path(frozen['anchor_registration']['model_path'])/'model.safetensors',donor,args.arm[:-3],int(args.arm[-3:])/100)
                assert (activity['selected_count'],activity['selected_elements'])=={'attn':(96,44040192),'mlp':(72,313786368),'all':(168,357826560)}[args.arm[:-3]]
                save(out/'tensor_activity.json',activity)
            save(out/'model_loaded.json',{'kwargs':model.kwargs,'version':model.version,'image_size':model.image_size,'arm':args.arm,'time':time.time()})
            return model
        alias='CCRInternMath_'+args.arm
        cfg.supported_VLM[alias]=construct
        spec=importlib.util.spec_from_file_location('ccr_native_run',E/'run.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
        native.githash=lambda **kwargs:'ccrlocal'
        sys.argv=[str(E/'run.py'),'--model',alias,'--data',args.dataset,'--work-dir',str(out/'outputs'),'--mode','infer']
        native.main()
        candidates=[q for q in (out/'outputs').rglob(alias+'_'+args.dataset+'.xlsx') if not q.is_symlink()]
        # Predictions only: no judge or score artifact belongs to this stage.
        assert len(candidates)==1 and len(calls)==1
        pred=pd.read_excel(candidates[0],keep_default_na=False)
        assert len(pred)==count and pred['index'].is_unique and set(pred['index'].astype(str))==set(data['index'].astype(str))
        assert not pred['prediction'].astype(str).str.contains('Failed to obtain answer via API',regex=False).any()
        left=data.sort_values('index').reset_index(drop=True);right=pred.sort_values('index').reset_index(drop=True)
        def _norm(value):return str(value).replace('_x000D_','\r')
        critical=set(c for c in ('index','question','answers','answer') if c in left.columns)
        truncated={}
        for column in left.columns:
            if column in ('image','image_path'):continue
            assert column in right,column
            sourcecol=left[column].fillna('').astype(str).map(_norm);written=right[column].fillna('').astype(str).map(_norm)
            if sourcecol.equals(written):continue
            # Undo the xlsx _x000D_ escape first; only a real 32767-character
            # truncation of a non-critical column may remain.
            assert column not in critical,column
            differing=[i for i in range(len(sourcecol)) if sourcecol.iloc[i]!=written.iloc[i]]
            for i in differing:
                a=sourcecol.iloc[i];b=written.iloc[i]
                assert len(a)>32767 and len(b)==32767 and a.startswith(b),(column,i)
            truncated[column]=len(differing)
        assert pred['prediction'].notna().all() and pred['prediction'].astype(str).str.strip().ne('').all()
        for path,digest in pins.items():assert sha(path)==digest,'source changed during run'
        save(out/'inference_complete.json',{'status':'native_predictions_complete_not_scored','dataset':args.dataset,'arm':args.arm,'count':len(pred),'prediction':str(candidates[0]),'prediction_sha256':sha(candidates[0]),'source_pins_unchanged':True,'excel_truncated_columns':truncated,'critical_columns_exact':True})
        code=0
    except BaseException as exc:
        save(out/'failed.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        save(out/'exit.json',{'exit_code':code,'finished':time.time(),'pid':os.getpid()})

if __name__=='__main__':main()
