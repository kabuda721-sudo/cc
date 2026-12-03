"""Native grounding evaluator with a scoped post-load residual hook."""
import os,sys,json,hashlib,time,argparse,fcntl,subprocess,traceback,runpy,socket,ast,shutil
from pathlib import Path
from runtime_paths import CACHE, DATA, KIT, LOCKS, MODEL, OUTPUT, frozen_preflight, task_pins
P=Path(__file__).resolve().parent
E=MODEL
COUNTS={'refcoco_val':10834,'refcoco+_val':10758,'refcocog_val':4896}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8388608),b''):h.update(block)
    return h.hexdigest()
def save(p,x):
    with open(p,'x') as f:json.dump(x,f,indent=2)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=list(COUNTS),required=True);parser.add_argument('--arm',choices=['anchor','old_ccr']+[s+a for s in ('attn','mlp','all') for a in ('020','030','045','055','070','080','090','095')],required=True);parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--attempt',required=True);parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--share-gpu',action='store_true');args=parser.parse_args()
    assert args.attempt.replace('_','').isalnum()
    out=OUTPUT/'grounding_grid_v1'/args.dataset/args.attempt;out.mkdir(parents=True,exist_ok=False);code=1
    try:
        locks=LOCKS;locks.mkdir(parents=True,exist_ok=True)
        device=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        own=[row.split(',') for row in procs.splitlines() if row.strip() and row.split(',')[0].strip()==device[0].strip()]
        if args.share_gpu:
            # Opt-in co-tenancy: only this account's own processes, hard cap, shared lock.
            lock=open(locks/f'gpu{args.gpu}_share.lock','a');fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            assert len(own)<6,'too many co-tenants'
        else:
            lock=open(locks/f'gpu{args.gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert int(device[1])<=100,'GPU not idle'
            assert not own,'GPU has compute process'
        free=shutil.disk_usage(out).free;assert free>=8*1024**3,'disk reserve'
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),HF_HOME=str(CACHE),HF_HUB_CACHE=str(CACHE),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',WORLD_SIZE='1',RANK='0',LOCAL_RANK='0',MASTER_ADDR='127.0.0.1')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        os.environ['MASTER_PORT']=str(port)
        os.chdir(E);sys.path.insert(0,str(E))
        native=E/'eval/refcoco/evaluate_grounding.py';loader=E/'internvl/model/__init__.py'
        assert sha(native)=='2df42c2838c1e7dc185882858667f5d1b3c19fa9108da5984e85299b7c6f69a5'
        assert sha(loader)=='a91b757c6559d00213b0dbf4528c3818e68a4c73dcc26e469923e23aa3a7b99a'
        anchor=E/'merged_model_name';donor=E/'experts/InternVL2_5-1B_Grounding'
        checkpoint=E/'ccr_v4_models/ccr_v4_internvl_grounding_expert_allmerge' if args.arm=='old_ccr' and args.dataset!='refcocog_val' else anchor
        source=E/'data/refcoco'/(args.dataset+'.jsonl')
        with open(source) as f:rows=[json.loads(line) for line in f if line.strip()]
        assert len(rows)==COUNTS[args.dataset]
        files=[native,loader,source,anchor/'model.safetensors',donor/'model.safetensors',checkpoint/'model.safetensors',P/'internvl_apply_v1.py',P/'internvl_residual_v1.py',Path(__file__).resolve()]
        files+=list((E/'internvl/model/internvl_chat').glob('*.py'))
        files+=[anchor/'config.json',donor/'config.json',checkpoint/'config.json',E/'internvl/train/dataset.py']
        pins={str(p):sha(p) for p in files}
        frozen_inputs=task_pins(args.dataset)
        assert all(pins.get(k)==v for k,v in frozen_inputs.items()), 'fresh baseline pin mismatch'
        save(out/'launch.json',{'pid':os.getpid(),'dataset':args.dataset,'arm':args.arm,'gpu':args.gpu,'uuid':device[0],'count':len(rows),'source_sha256':pins,'checkpoint':str(checkpoint),'free_bytes':free,'preflight_only':args.preflight_only,'share_gpu':args.share_gpu,'time':time.time()})
        if args.preflight_only:save(out/'preflight_passed.json',{'passed':True});code=0;return
        import torch
        import internvl.model as native_model
        from internvl_apply_v1 import apply_route
        original=native_model.load_model_and_tokenizer;calls=[]
        def hooked(native_args):
            assert not calls,'duplicate loading';assert native_args.checkpoint==str(checkpoint)
            model,tokenizer=original(native_args);calls.append(True)
            if args.arm not in ('anchor','old_ccr'):
                activity=apply_route(model,anchor/'model.safetensors',donor/'model.safetensors',args.arm[:-3],int(args.arm[-3:])/100)
                assert activity['selected_count']=={'attn':96,'mlp':72,'all':168}[args.arm[:-3]]
                save(out/'tensor_activity.json',activity)
            save(out/'model_loaded.json',{'image_size':model.config.force_image_size or model.config.vision_config.image_size,'use_thumbnail':model.config.use_thumbnail,'template':model.config.template,'time':time.time()})
            return model,tokenizer
        native_model.load_model_and_tokenizer=hooked
        outputs=out/'outputs';outputs.mkdir()
        sys.argv=[str(native),'--checkpoint',str(checkpoint),'--datasets',args.dataset,'--dynamic','--out-dir',str(outputs)]
        context=runpy.run_path(str(native),run_name='__main__')
        assert len(calls)==1
        paths=list(outputs.glob(args.dataset+'_*.json'));assert len(paths)==1
        predictions=json.loads(paths[0].read_text());assert len(predictions)==len(rows)
        hits=[]
        for row,pred in zip(rows,predictions):
            assert pred['gt_bbox']==row['bbox'] and pred['hw']==[row['height'],row['width']]
            assert isinstance(pred['answer'],str)
            boxes=context['PATTERN'].findall(pred['answer'])
            try:box=tuple(float(v) for v in boxes[0])
            except (ValueError,IndexError,TypeError):box=(0.,0.,0.,0.)
            prediction=torch.tensor(box,dtype=torch.float32).view(-1,4)
            target=torch.tensor(pred['gt_bbox'],dtype=torch.float32).view(-1,4)
            if prediction.sum()>=4:prediction=prediction/1000
            prediction[:,0::2]*=pred['hw'][1];prediction[:,1::2]*=pred['hw'][0]
            iou,_=context['box_iou'](prediction,target)
            hits.append(bool(iou.item()>=.5))
        summaries=list(outputs.glob('*.txt'));assert len(summaries)==1
        lines=[ast.literal_eval(line) for line in summaries[0].read_text().splitlines() if line.strip()]
        assert len(lines)==1 and lines[0][1]==args.dataset
        native_accuracy=float(lines[0][2].split(':',1)[1].strip())
        accuracy=sum(hits)/len(hits);assert abs(accuracy-native_accuracy)<1e-12
        for path,h in pins.items():assert sha(path)==h,path
        save(out/'recomputed_hits.json',{'label':'audit recomputation in native dataset order','hits':hits})
        save(out/'complete.json',{'status':'native_complete_pending_independent_review','count':len(rows),'score_percent':accuracy*100,'hits':sum(hits),'native_summary_matches':True,'ground_truth_order_unchanged':True,'prediction':str(paths[0]),'prediction_sha256':sha(paths[0]),'source_pins_unchanged':True})
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
        code=0
    except BaseException as exc:
        save(out/'failed.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
    finally:save(out/'exit.json',{'exit_code':code,'pid':os.getpid(),'finished':time.time()})
if __name__=='__main__':main()
