"""Native math scoring and manuscript category aggregation."""
import os,sys,logging,json,hashlib,shutil,time,re,argparse
from pathlib import Path
from runtime_paths import DATA, KIT, OUTPUT
ROOT=OUTPUT
PROJ=KIT
MODEL='gpt-4o-mini-2024-07-18'
CATEGORY={'MathVista_MINI':['geometry reasoning','algebraic reasoning','geometry problem solving'],
          'MathVision_MINI':['metric geometry - angle','metric geometry - area','metric geometry - length','solid geometry']}
KEY={'MathVista_MINI':'Task&Skill','MathVision_MINI':'Subject'}
COUNTS={'MathVista_MINI':1000,'MathVision_MINI':304}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=list(COUNTS),required=True);ap.add_argument('--attempt',required=True);ap.add_argument('--nproc',type=int,default=4);args=ap.parse_args()
    logging.disable(100)
    null=os.open(os.devnull,os.O_WRONLY);os.dup2(null,1);os.dup2(null,2);os.close(null)
    class Suppressed:
        def write(self,s):return len(s)
        def flush(self):pass
        def isatty(self):return False
    sys.stdout=Suppressed();sys.stderr=Suppressed()

    out=ROOT/'math_score_v1'/args.task/args.attempt;out.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        with (out/name).open('w') as f:json.dump(obj,f,indent=2,ensure_ascii=False);f.write('\n')
    state={'task':args.task,'attempt':args.attempt,'started':time.time(),'requested_model':MODEL,'pid':os.getpid()}
    save('status.json',state)
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',LMUData=str(DATA),TOKENIZERS_PARALLELISM='false',TMPDIR=str(out/'scratch'))
        (out/'scratch').mkdir()
        sys.dont_write_bytecode=True
        for k in ('LOCAL_LLM', 'FORCE_LOCAL'):
            os.environ.pop(k, None)
        creds = {k: os.environ.get(k) for k in ('OPENAI_API_KEY', 'OPENAI_API_BASE')}
        if not all(creds.values()):
            raise ValueError('Set OPENAI_API_KEY and OPENAI_API_BASE in the environment')
        import dotenv
        dotenv.dotenv_values=lambda *a,**kw:{}
        dotenv.load_dotenv=lambda *a,**kw:False
        def audit(event,a):
            if event=='open' and isinstance(a[0],(str,bytes,os.PathLike)):
                p=Path(os.path.abspath(os.fsdecode(a[0])))
                if p.name=='.env' or p.name.startswith('.env.') or '.git' in p.parts:raise PermissionError('restricted read')
                mode=a[1] if len(a)>1 else None
                flags=a[2] if len(a)>2 and isinstance(a[2],int) else 0
                if ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)) and not p.is_relative_to(out) and str(p)!=os.devnull:raise PermissionError('restricted write')
            if event in ('os.remove','os.rmdir','os.rename'):
                touched=[Path(os.path.abspath(os.fsdecode(x))) for x in a[:2 if event=='os.rename' else 1] if isinstance(x,(str,bytes,os.PathLike))]
                if not all(p.is_relative_to(out/'scratch') for p in touched):raise PermissionError('artifact deletion or rename disabled')
            if event=='subprocess.Popen':raise PermissionError('subprocess disabled')
        sys.addaudithook(audit)
        import requests
        endpoint=creds['OPENAI_API_BASE']
        if endpoint=='OFFICIAL':endpoint='https://api.openai.com/v1/chat/completions'
        original=requests.sessions.Session.request
        counts={}
        def restricted(self,method,url,*a,**kw):
            if method.upper()!='POST' or url!=endpoint:raise PermissionError('nonjudge HTTP blocked')
            kw['allow_redirects']=False
            r=original(self,method,url,*a,**kw)
            counts[str(r.status_code)]=counts.get(str(r.status_code),0)+1
            return r
        requests.sessions.Session.request=restricted
        import signal
        signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TimeoutError('probe deadline')))
        signal.alarm(90)
        probe=requests.post(endpoint,headers={'Authorization':'Bearer '+creds['OPENAI_API_KEY'],'Content-Type':'application/json'},json={'model':MODEL,'messages':[{'role':'user','content':'Reply OK.'}],'max_tokens':4,'temperature':0},timeout=60)
        signal.alarm(0)
        body=probe.json();returned=body.get('model')
        info={'http_status':probe.status_code,'requested_model':MODEL,'returned_model':returned if isinstance(returned,str) and re.fullmatch(r'[a-zA-Z0-9._:/-]{1,100}',returned) and creds['OPENAI_API_KEY'] not in returned else 'redacted_or_invalid','content_nonempty':bool(body.get('choices',[{}])[0].get('message',{}).get('content'))}
        save('connectivity.json',info)
        assert probe.status_code==200 and info['content_nonempty'] and info['returned_model']==MODEL
        del body,probe
        sys.path.insert(0,str(PROJ))
        import pandas as pd
        from vlmeval.dataset.image_vqa import MathVista,MathVision
        from vlmeval.smp import load
        cls={'MathVista_MINI':MathVista,'MathVision_MINI':MathVision}[args.task]
        files=['vlmeval/dataset/image_vqa.py','vlmeval/dataset/utils/mathvista.py','vlmeval/dataset/utils/mathv.py','vlmeval/dataset/utils/judge_util.py','vlmeval/api/gpt.py','vlmeval/api/base.py','vlmeval/smp/misc.py','vlmeval/config.py','run.py']
        pins={str(PROJ/rel):sha(PROJ/rel) for rel in files}
        assert pins[str(PROJ/'vlmeval/dataset/image_vqa.py')]=='22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae'
        save('source_pins.json',pins)
        receipt=ROOT/'math_infer_v5'/args.task/args.attempt/'inference_complete.json'
        rec=json.loads(receipt.read_text());src=Path(rec['prediction'])
        assert sha(src)==rec['prediction_sha256']
        dest=out/src.name;shutil.copyfile(src,dest)
        data=pd.read_excel(dest)
        ids=pd.read_csv(DATA/(args.task+'.tsv'),sep='\t',usecols=['index'])
        assert len(data)==COUNTS[args.task] and data['index'].is_unique and set(data['index'].map(str))==set(ids['index'].map(str))
        save('input_identity.json',{'receipt':str(receipt),'receipt_sha256':sha(receipt),'source':str(src),'source_sha256':sha(src),'copy':str(dest),'copy_sha256':sha(dest),'index_identity':True})
        state.update(phase='scoring',started_scoring=time.time());save('status.json',state)
        score=cls.evaluate(str(dest),model=MODEL,nproc=args.nproc)
        storage=dest.with_name(dest.stem+'_'+MODEL+'.xlsx');cache=dest.with_name(dest.stem+'_'+MODEL+'.pkl')
        scored=load(str(storage));cached=load(str(cache))
        assert len(scored)==COUNTS[args.task] and scored['index'].is_unique
        assert list(scored['index'])==list(data['index']) and set(cached)==set(data['index'])
        logs=scored['log'].fillna('').astype(str)
        failed=int(logs.str.contains('All 5 retries failed|Failed to obtain answer',regex=True).sum())
        noncanonical=int((~logs.isin(['Succeed','Prefetch succeed'])).sum())
        missing=int(scored['res'].isna().sum())
        key=KEY[args.task]
        overall=score.loc[score[key]=='Overall'].iloc[0]
        wanted=[c.lower().strip() for c in CATEGORY[args.task]]
        table={str(row[key]).strip().lower():row for _,row in score.iterrows()}
        missing_rows=[c for c in wanted if c not in table]
        assert not missing_rows,missing_rows
        rows=[{key:str(table[c][key]),'tot':int(table[c]['tot']),'hit':int(table[c]['hit']),'acc':float(table[c]['acc'])} for c in wanted]
        mean=sum(r['acc'] for r in rows)/len(rows)
        assert failed==0 and noncanonical==0 and missing==0
        for p,h in pins.items():assert sha(p)==h,p
        save('complete.json',{'status':'native_judged_complete','task':args.task,'attempt':args.attempt,'count':COUNTS[args.task],'overall':float(overall['acc']),'hit':int(overall['hit']),'manuscript_category_mean':mean,'manuscript_category_rows':rows,'failed_logs':failed,'noncanonical_logs':noncanonical,'na_results':missing,'prediction_unchanged':sha(src)==sha(dest),'judge_model':MODEL,'native_statistics':score.to_dict('records'),'source_pins_unchanged':True,'scored_file':str(storage),'scored_sha256':sha(storage)})
        state.update(phase='complete',finished=time.time());save('status.json',state)
    except BaseException as exc:
        save('failed.json',{'type':type(exc).__name__,'message':str(exc).replace(creds.get('OPENAI_API_KEY') or '\x00', '[redacted]') if 'creds' in locals() else str(exc),'time':time.time()})
        state.update(phase='failed',error_category=type(exc).__name__);save('status.json',state)
        raise SystemExit(1)
if __name__=='__main__':main()
