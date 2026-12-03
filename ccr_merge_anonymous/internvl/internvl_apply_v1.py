"""Apply strict CCR from immutable checkpoint tensors; never resident arithmetic."""
import hashlib
import torch
from safetensors import safe_open
from internvl_residual_v1 import expected_keys, merge_tensor


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def apply_route(model, anchor_path, donor_path, scope, alpha):
    if getattr(model,'_ccr_attempted',False):
        raise ValueError('model has already attempted a route')
    keys=expected_keys(scope)
    params=dict(model.named_parameters())
    before={k:tensor_hash(p) for k,p in params.items()}
    with safe_open(str(anchor_path),framework='pt',device='cpu') as a, safe_open(str(donor_path),framework='pt',device='cpu') as e:
        ak=set(a.keys()); ek=set(e.keys())
        # Validate all selected source values before any mutation.
        for k in keys:
            if k not in params or k not in ak or k not in ek:
                raise ValueError('missing selected parameter: '+k)
            av=a.get_tensor(k); ev=e.get_tensor(k); p=params[k]
            if tuple(p.shape)!=tuple(av.shape):
                raise ValueError('resident shape mismatch: '+k)
            merge_tensor(av,ev,alpha,p.dtype)
            if not torch.equal(p.detach().cpu(),av.to(p.dtype)):
                raise ValueError('resident parameter is not fresh anchor: '+k)
        model._ccr_attempted=True
        activity=[]
        with torch.no_grad():
            for k in keys:
                p=params[k]
                candidate=merge_tensor(a.get_tensor(k),e.get_tensor(k),alpha,p.dtype)
                p.copy_(candidate.to(p.device))
                digest=tensor_hash(p)
                if digest!=tensor_hash(candidate):
                    raise ValueError('copy verification failed: '+k)
                activity.append({'key':k,'elements':p.numel(),'dtype':str(p.dtype),'before_sha256':before[k],'after_sha256':digest})
    untouched={k:v for k,v in before.items() if k not in keys}
    if any(tensor_hash(params[k])!=v for k,v in untouched.items()):
        raise ValueError('non-scope parameter changed')
    return {'scope':scope,'alpha':alpha,'selected_count':len(keys),'selected_elements':sum(params[k].numel() for k in keys),'arithmetic':'FP32(checkpoint_F16_A)+alpha*(FP32(checkpoint_F16_E)-FP32(checkpoint_F16_A)) -> F16 -> native dtype','non_scope_unchanged':True,'non_scope_sha256':untouched,'activity':activity}
