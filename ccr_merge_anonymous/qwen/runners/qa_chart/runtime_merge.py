"""Experimental in-memory CCR variants. Checkpoints are read-only inputs."""
from contextlib import ExitStack
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open


class CheckpointTensorReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.stack = ExitStack()
        self.handles = {}
        index = self.directory / 'model.safetensors.index.json'
        if index.exists():
            self.mapping = json.loads(index.read_text())['weight_map']
        else:
            files = sorted(self.directory.glob('*.safetensors'))
            if len(files) != 1:
                raise ValueError(f'Expected an index or one weight file: {directory}')
            with safe_open(str(files[0]), framework='pt', device='cpu') as f:
                self.mapping = {k: files[0].name for k in f.keys()}
        missing = [f for f in set(self.mapping.values()) if not (self.directory / f).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing weight shards in {directory}: {missing}')

    def get(self, name):
        filename = self.mapping[name]
        if filename not in self.handles:
            self.handles[filename] = self.stack.enter_context(
                safe_open(str(self.directory / filename), framework='pt', device='cpu'))
        return self.handles[filename].get_tensor(name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()


PATTERN = re.compile(r'^(?:language_model\.)?model\.layers\.\d+\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$')


def selected(name, tensor, scope):
    if scope not in ('all', 'mlp', 'attn'):
        raise ValueError(scope)
    match = PATTERN.match(name)
    return bool(match and tensor.ndim == 2 and tensor.is_floating_point()
                and (scope == 'all' or match.group(1).startswith('mlp.' if scope == 'mlp' else 'self_attn.')))


def linear(anchor, source, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    if alpha == 0:
        return anchor.clone()
    if alpha == 1:
        return source.to(anchor.dtype).clone()
    return (anchor.float() + alpha * (source.float() - anchor.float())).to(anchor.dtype)


@torch.no_grad()
def apply_route(model, donor, *, scope, method, alpha=.5, base=None, guards=(), input_moments=None, on_record=None):
    records = []
    total = changed = mechanism_changed = 0
    for name, parameter in model.named_parameters():
        if not selected(name, parameter, scope):
            continue
        # Compute one tensor at a time on the already-resident model device.
        # This avoids repeated CPU FP16 scans for multi-billion-parameter models.
        a = parameter.detach().clone()
        s = donor.get(name).to(a.device)
        if a.shape != s.shape:
            raise ValueError(f'Donor shape mismatch: {name}: {s.shape} != {a.shape}')
        stats = {'name': name, 'elements': a.numel()}
        if method == 'linear':
            import os
            if alpha != float(os.environ['CCR_EXPECTED_ALPHA']):
                raise ValueError('Runtime coefficient differs from frozen alpha')
            stats['runtime_alpha'] = alpha
            result = linear(a, s, alpha)
        elif method == 'direction':
            from internvl_method.tensor_transforms import direction_transform
            result = direction_transform(a, s, [g.get(name).to(a.device) for g in guards], beta=alpha)
        elif method == 'protected':
            from qwen_method.protected_residual import transform_tensor
            if base is None:
                raise ValueError('protected method requires a pretrained reference')
            result = transform_tensor(name, a, base.get(name), s, scope=scope, alpha=alpha, stats=stats)
        elif method == 'activation_protected':
            from qwen_method.activation_protection import transform_tensor
            if base is None or input_moments is None:
                raise ValueError('activation protection requires pretrained reference and frozen input moments')
            moment = input_moments.get_tensor(name) if hasattr(input_moments, 'get_tensor') else input_moments[name]
            result = transform_tensor(name, a, base.get(name), s, moment,
                                      scope=scope, alpha=alpha, stats=stats)
        else:
            raise ValueError(method)
        if result.shape != a.shape or not torch.isfinite(result).all():
            raise ValueError(f'Invalid transformed tensor: {name}')
        if result.dtype != a.dtype:
            raise ValueError(f'Transform changed destination dtype: {name}')
        count = int((result != a).sum())
        source_change = int((result != s.to(a.dtype)).sum())
        reference = s.to(a.dtype) if method == 'direction' else (linear(a, s, alpha) if method in ('protected','activation_protected') else a)
        intervention = int((result != reference).sum())
        stats.update(compute_device=str(a.device), changed_elements=count, changed_fraction=count / a.numel(),
                     changed_from_source_fraction=source_change/a.numel(),
                     mechanism_changed_fraction=intervention/a.numel())
        records.append(stats)
        total += a.numel()
        changed += count
        mechanism_changed += intervention
        parameter.copy_(result.to(parameter.device))
        if on_record:
            on_record(stats)
    return {'selected_tensors': len(records), 'selected_elements': total,
            'changed_elements': changed, 'changed_fraction': changed / max(1, total),
            'mechanism_changed_fraction': mechanism_changed/max(1, total), 'records': records}
