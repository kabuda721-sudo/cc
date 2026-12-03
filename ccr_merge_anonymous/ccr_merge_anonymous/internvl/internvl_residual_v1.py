"""Strict language scopes and checkpoint-precision CCR arithmetic."""
import math
import torch


def expected_keys(scope):
    if scope not in ('attn', 'mlp', 'all'):
        raise ValueError('unsupported scope')
    suffixes=[]
    if scope in ('attn','all'):
        suffixes += ['self_attn.'+p+'_proj.weight' for p in ('q','k','v','o')]
    if scope in ('mlp','all'):
        suffixes += ['mlp.'+p+'_proj.weight' for p in ('gate','up','down')]
    return tuple('language_model.model.layers.'+str(i)+'.'+s for i in range(24) for s in suffixes)


def merge_tensor(anchor, donor, alpha, destination_dtype):
    if not isinstance(alpha,(float,int)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('invalid alpha')
    if anchor.dtype != torch.float16 or donor.dtype != torch.float16:
        raise ValueError('source tensors must retain checkpoint FP16 precision')
    if anchor.shape != donor.shape or anchor.device.type != 'cpu' or donor.device.type != 'cpu':
        raise ValueError('source shape/device mismatch')
    if destination_dtype not in (torch.float16,torch.bfloat16):
        raise ValueError('unsupported inference dtype')
    if not bool(torch.isfinite(anchor).all()) or not bool(torch.isfinite(donor).all()):
        raise ValueError('nonfinite source')
    out=(anchor.float()+alpha*(donor.float()-anchor.float())).to(torch.float16)
    if not bool(torch.isfinite(out).all()):
        raise ValueError('nonfinite residual')
    return out.to(destination_dtype)
