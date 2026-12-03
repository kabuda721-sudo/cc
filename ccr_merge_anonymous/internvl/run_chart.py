"""Isolated full ChartQA pilot; upstream files and checkpoints stay unchanged."""
import os,sys,json,hashlib,time,argparse,importlib.util,fcntl,subprocess,traceback
from pathlib import Path
from runtime_paths import CACHE, DATA, KIT, LOCKS, MODEL, OUTPUT, frozen_preflight, native_factory, task_pins
P=Path(__file__).resolve().parent
E=KIT

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8388608),b''):h.update(x)
    return h.hexdigest()
def save(path,value):
    with open(path,'x') as f:json.dump(value,f,indent=2)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['anchor','old_ccr']+[s+v for s in ('attn','mlp','all') for v in ('025','050','075','100')],required=True);ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--attempt',required=True);ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    if not args.attempt.replace('_','').isalnum():raise ValueError('invalid attempt')
    out=OUTPUT/'chart_grid_v2'/args.attempt;out.mkdir(parents=True,exist_ok=False)
    code=1
    try:
        lockdir=LOCKS;lockdir.mkdir(parents=True,exist_ok=True)
        # Hold an additional project lock; full device occupancy is checked below.
        lock=open(lockdir/f'gpu{args.gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        if int(gpu[1].strip())>100:raise RuntimeError('GPU not idle')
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
        donor=Path(frozen['chart_metadata']['source'])/'model.safetensors'
        pins=dict(frozen['sha256']);pins[str(donor)]=sha(donor)
        for name in ('internvl_residual_v1.py','internvl_apply_v1.py','run_chart.py'):pins[str(P/name)]=sha(P/name)
        source=DATA/'ChartQA_TEST.tsv';data=pd.read_csv(source,sep='\t');assert len(data)==2500 and data['index'].is_unique
        factory=native_factory(MODEL/('ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all' if args.arm=='old_ccr' else 'merged_model_name'))
        assert all(pins.get(k)==h for k,h in task_pins('ChartQA_TEST').items()), 'selected task pin mismatch'
        save(out/'launch.json',{'pid':os.getpid(),'time':time.time(),'arm':args.arm,'gpu':args.gpu,'uuid':gpu[0],'source_sha256':pins,'count':len(data),'registration':factory.keywords,'preflight_only':args.preflight_only})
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
        alias='CCRInternChartGrid_'+args.arm
        cfg.supported_VLM[alias]=construct
        spec=importlib.util.spec_from_file_location('ccr_native_run',E/'run.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
        native.githash=lambda **kwargs:'ccrlocal'
        sys.argv=[str(E/'run.py'),'--model',alias,'--data','ChartQA_TEST','--work-dir',str(out/'outputs')]
        native.main()
        candidates=[q for q in (out/'outputs').rglob(alias+'_ChartQA_TEST.xlsx') if not q.is_symlink()]
        scores=[q for q in (out/'outputs').rglob(alias+'_ChartQA_TEST_acc.csv') if not q.is_symlink()]
        assert len(candidates)==1 and len(scores)==1 and len(calls)==1
        pred=pd.read_excel(candidates[0],keep_default_na=False)
        assert len(pred)==2500 and pred['index'].is_unique and set(pred['index'].astype(str))==set(data['index'].astype(str))
        assert not pred['prediction'].astype(str).str.contains('Failed to obtain answer via API',regex=False).any()
        result=pd.read_csv(scores[0]);assert len(result)>0
        for path,digest in pins.items():assert sha(path)==digest,'source changed during run'
        save(out/'complete.json',{'status':'native_complete_pending_independent_review','count':len(pred),'scores':result.to_dict(orient='records'),'prediction':str(candidates[0]),'prediction_sha256':sha(candidates[0]),'score_path':str(scores[0]),'score_sha256':sha(scores[0]),'source_pins_unchanged':True})
        code=0
    except BaseException as exc:
        save(out/'failed.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        save(out/'exit.json',{'exit_code':code,'finished':time.time(),'pid':os.getpid()})

if __name__=='__main__':main()
