"""Validation-only hooks; frozen native loader/prompt/scorer and linear formula unchanged."""
import json
import os
from pathlib import Path

def validate_contract(promotion, spec=None):
    if spec is None: spec=json.loads((Path(os.environ['CCR_SEARCH_SPEC'])).read_text())
    candidates={c['id']:c for c in spec['candidates']}
    if promotion.get('id') not in candidates: raise ValueError('Unregistered candidate')
    c=candidates[promotion['id']]
    if promotion.get('authorized') is not True or promotion.get('family')!='qwen' or promotion.get('tasks')!=[c['task']]: raise ValueError('Wrong authorization/family/task')
    expected={'anchor':spec['anchor'],'donor':spec['donor'],'scope':c['scope'],'alpha':c['alpha'],'method':'linear'}
    if promotion.get('route')!=expected: raise ValueError('Route differs from fixed registration')
    for key in ('selected_tensors','selected_elements','expected_count','native_task'):
        if promotion.get(key)!=c[key]: raise ValueError('Wrong registered budget/count/task')
    if promotion.get('native_settings')!=spec['native_settings']: raise ValueError('Native settings changed')
    allowed={'id','family','authorized','authorization','purpose','tasks','route','search_spec_sha256','code_sha256','selected_tensors','selected_elements','expected_count','native_task','native_settings'}
    if set(promotion)-allowed: raise ValueError('Unregistered extra setting')
    return c

def install(ns):
    import torch
    import runtime_merge
    from checkpoint_schema import AUDIT
    audit = AUDIT
    original_validate=ns['validate_promotion']
    def validate(promotion):
        validate_contract(promotion)
        return original_validate(promotion)
    ns['main'].__globals__['validate_promotion']=validate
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
