"""Validation-only hooks; frozen native loader/prompt/scorer and linear formula unchanged."""
import json
from pathlib import Path

def install(ns):
    import torch
    import runtime_merge
    from checkpoint_schema import AUDIT
    audit = AUDIT
    original_linear=runtime_merge.linear
    def finite_linear(anchor, source, alpha):
        if not torch.isfinite(anchor).all() or not torch.isfinite(source).all():
            raise ValueError('Nonfinite anchor/donor selected tensor')
        return original_linear(anchor, source, alpha)
    runtime_merge.linear=finite_linear
    original=ns['apply_runtime_route']
    def checked(model, route, activity_path):
        if route.get('method')!='linear': raise ValueError('Only frozen linear search allowed')
        expected=audit['scopes'][route['scope']]
        actual={name:list(p.shape) for name,p in model.named_parameters() if runtime_merge.selected(name,p,route['scope'])}
        if actual!=expected['keys']: raise ValueError('Loaded model scope/schema differs from audited scope')
        activity=original(model,route,activity_path)
        for key in ('selected_tensors','selected_elements'):
            if activity[key]!=expected[key]: raise ValueError('Wrong runtime scope budget: '+key)
        if {r['name'] for r in activity['records']}!=set(expected['keys']): raise ValueError('Wrong runtime tensor keys')
        return activity
    ns['main'].__globals__['apply_runtime_route']=checked
