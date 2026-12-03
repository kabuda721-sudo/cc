"""One frozen route, one native final invocation; shared code stays unchanged.

Supports seven VLMEval tasks and each backbone's original three grounding
tasks. The only runtime patches are model-loading hooks applying frozen
weights. Prompts, image preprocessing, generation and metrics stay native.
"""
import argparse
import ast
from contextlib import ExitStack
import csv
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys
import time

QA_COUNTS = {'VizWiz': 4319, 'GQA_TestDev_Balanced': 12578,
             'MathVista_MINI': 1000, 'MathVision_MINI': 304,
             'ChartQA_TEST': 2500, 'TextVQA_VAL': 5000, 'OCRVQA_TESTCORE': 3072}
GROUND = ('RefCOCO', 'RefCOCO+', 'RefCOCOg')
QWEN_TASKS = dict(zip(GROUND, ('refcoco_bbox_rec_val', 'refcoco+_bbox_rec_val', 'refcocog_bbox_rec_val')))
INTERN_TASKS = dict(zip(GROUND, ('refcoco_val', 'refcoco+_val', 'refcocog_val')))
GROUND_COUNTS = {'qwen': dict(zip(GROUND, (25080, 10758, 14432))),
                 'internvl': dict(zip(GROUND, (10834, 10758, 4896)))}
CATEGORIES = {'MathVista_MINI': ('geometry reasoning', 'algebraic reasoning', 'geometry problem solving'),
              'MathVision_MINI': ('metric geometry - angle', 'metric geometry - area', 'metric geometry - length', 'solid geometry')}
METHODS = {None, '', 'linear', 'direction', 'protected', 'activation_protected',
           'gates', 'output_regression', 'instruction_right_subspace'}
ERRORS = ('Failed to obtain answer via API', 'API failed', 'CUDA out of memory')


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


class RedactedStream:
    def __init__(self, stream, secrets): self.stream, self.secrets = stream, secrets
    def write(self, text):
        for secret in self.secrets: text = text.replace(secret, '[REDACTED]')
        return self.stream.write(text)
    def flush(self): return self.stream.flush()
    def __getattr__(self, name): return getattr(self.stream, name)


def load_judge_environment(base):
    return False


def validate_promotion(spec):
    if spec.get('authorized') is not True: raise PermissionError('Final promotion is not authorized/frozen')
    if spec.get('family') not in ('qwen', 'internvl'): raise ValueError('Unknown backbone')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', spec.get('id', '')): raise ValueError('Unsafe final id')
    tasks = spec.get('tasks', [spec.get('task')])
    if not tasks or len(set(tasks)) != len(tasks): raise ValueError('Empty/duplicate tasks')
    if not all(t in QA_COUNTS or t in GROUND for t in tasks): raise ValueError('Unknown native task')
    if any(t in GROUND for t in tasks) and not all(t in GROUND for t in tasks):
        raise ValueError('QA and grounding need separate native invocations')
    route = spec['route']
    if route.get('method') not in METHODS: raise ValueError('Unsupported frozen route method')
    if not Path(route['anchor']).is_dir(): raise FileNotFoundError('Anchor checkpoint missing')
    if route.get('checkpoint_view'):
        view = Path(route['checkpoint_view'])
        meta = json.loads((view/'VIEW_MANIFEST.json').read_text())
        if Path(meta['source_checkpoint']).resolve() != Path(route['anchor']).resolve():
            raise ValueError('Checkpoint view does not match anchor')
    if route.get('method') == 'output_regression':
        if file_sha(route['patch']) != route['patch_sha256']: raise ValueError('Output patch hash differs')
    elif route.get('method') == 'gates':
        if file_sha(route['gates']) != route['gates_sha256']: raise ValueError('Gate file hash differs')
    if route.get('method') not in (None, '', 'output_regression'):
        if not Path(route['donor']).is_dir(): raise FileNotFoundError('Donor checkpoint missing')
    if route.get('method') in ('protected', 'activation_protected', 'instruction_right_subspace'):
        if not Path(route['base']).is_dir(): raise FileNotFoundError('Base checkpoint missing')
    return tasks


def apply_runtime_route(model, route, activity_path):
    method = route.get('method')
    if not method:
        activity = {'method': 'checkpoint', 'selected_tensors': 0, 'anchor': route['anchor']}
    elif method == 'output_regression':
        from output_regression_runtime import apply_frozen_output_patch_
        activity = apply_frozen_output_patch_(model, route['patch'], alpha=route.get('alpha', 1.),
                                             expected_sha256=route['patch_sha256'])
    else:
        from runtime_merge import CheckpointTensorReader, apply_route
        with ExitStack() as stack:
            donor = stack.enter_context(CheckpointTensorReader(route['donor']))
            base = stack.enter_context(CheckpointTensorReader(route['base'])) if route.get('base') else None
            guards = [stack.enter_context(CheckpointTensorReader(p)) for p in route.get('guards', [])]
            if method == 'instruction_right_subspace':
                from subspace_recovery import apply_loaded_
                activity = apply_loaded_(model, donor, base, scope=route['scope'],
                    alpha=route.get('alpha', .5), gamma=route.get('gamma', 1.),
                    rank=route.get('rank', 16), seed=route.get('seed', 0))
            elif method == 'gates':
                from internvl_method.gate_calibration import apply_frozen_gates_
                gates = json.loads(Path(route['gates']).read_text())
                if not gates['trained']: raise ValueError('Gates not trained/frozen')
                activity = {'selected_tensors': apply_frozen_gates_(model, donor, gates), 'method': method}
            else:
                moments = None
                if method == 'activation_protected':
                    from feature_moments import frozen_moments
                    moments = stack.enter_context(frozen_moments(route))
                activity = apply_route(model, donor, scope=route['scope'], method=method,
                                       alpha=route.get('alpha', .5), base=base,
                                       guards=guards, input_moments=moments)
    write(activity_path, activity)
    if method and activity['selected_tensors'] == 0: raise RuntimeError('Empty runtime intervention')
    return activity


def install_qwen_loader_hook(cls, route, activity_path):
    original = cls.__init__
    def wrapped(self, *args, **kwargs):
        original(self, *args, **kwargs)
        apply_runtime_route(self.model, route, activity_path)
    cls.__init__ = wrapped
    return original


def install_intern_loader_hook(module, route, activity_path):
    original = module.load_model_and_tokenizer
    def wrapped(*args, **kwargs):
        model, tokenizer = original(*args, **kwargs)
        apply_runtime_route(model, route, activity_path)
        return model, tokenizer
    module.load_model_and_tokenizer = wrapped
    return original


def unique_resolved(paths):
    return sorted({p.resolve() for p in paths})


def read_native_score(path, task):
    with Path(path).open(encoding='utf-8-sig') as handle: rows = list(csv.reader(handle))
    if task in CATEGORIES:
        values = {}
        for row in rows:
            if row and row[0].strip().lower() in CATEGORIES[task]:
                key = row[0].strip().lower()
                if key in values: raise ValueError('Duplicate category row')
                values[key] = float(row[-1])
        if set(values) != set(CATEGORIES[task]): raise ValueError('Missing math category')
        value = sum(values.values())/len(values)
    else:
        values = None
        if 'Overall' not in rows[0] or len(rows) != 2: raise ValueError('Unexpected Overall score format')
        value = float(rows[1][rows[0].index('Overall')])
    if not math.isfinite(value) or not 0 <= value <= 100: raise ValueError('Invalid score')
    return value, values


def summarize_qa(output, run_id, tasks):
    import pandas as pd
    summary = {}
    for task in tasks:
        predictions = unique_resolved((output/run_id).rglob(run_id+'_'+task+'.xlsx'))
        if len(predictions) != 1: raise ValueError('Missing/ambiguous native predictions: '+task)
        frame = pd.read_excel(predictions[0])
        if len(frame) != QA_COUNTS[task] or frame['index'].duplicated().any():
            raise ValueError('Incomplete/duplicate final sample set: '+task)
        if any(any(e in str(p) for e in ERRORS) for p in frame['prediction']):
            raise ValueError('API/infrastructure error in final prediction: '+task)
        # Empty native generations are genuine model errors already scored by
        # the original evaluator; retain/count them, never discard or rerun.
        empty_count = int((frame['prediction'].isna() | (frame['prediction'].astype(str).str.strip() == '')).sum())
        suffix = '*'+task+'*_score.csv' if task in CATEGORIES else '*'+task+'_acc.csv'
        scores = unique_resolved((output/run_id).rglob(suffix))
        if len(scores) != 1: raise ValueError('Missing/ambiguous native score file: '+task)
        value, values = read_native_score(scores[0], task)
        summary[task] = {'score': value, 'count': len(frame), 'empty_prediction_count': empty_count, 'category_scores': values,
                         'prediction_file': str(predictions[0]), 'prediction_sha256': file_sha(predictions[0]),
                         'score_file': str(scores[0]), 'score_sha256': file_sha(scores[0])}
    return summary


def summarize_qwen_ground(output, tasks):
    paths = list(output.rglob('*results.json'))
    if len(paths) != 1: raise ValueError('Missing/ambiguous LMMS results.json')
    result = json.loads(paths[0].read_text()); summary = {}
    for task in tasks:
        native = QWEN_TASKS[task]
        count = result['n-samples'][native]['effective']
        if count != GROUND_COUNTS['qwen'][task]: raise ValueError('Wrong Qwen native expression count')
        samples = list(output.rglob('*_samples_'+native+'.jsonl'))
        if len(samples) != 1: raise ValueError('Missing/ambiguous native Qwen sample log')
        seen = set()
        with samples[0].open() as handle:
            for line in handle:
                record = json.loads(line)
                doc_id = record['doc_id']
                if doc_id in seen: raise ValueError('Duplicate Qwen sample ID')
                seen.add(doc_id)
                response = json.dumps(record.get('filtered_resps', record.get('resps')))
                if any(error in response for error in ERRORS): raise ValueError('Failed Qwen final prediction')
        if len(seen) != count: raise ValueError('Incomplete native Qwen sample log')
        value = 100*float(result['results'][native]['refcoco_ACC@0.5,none'])
        if not math.isfinite(value) or not 0 <= value <= 100: raise ValueError('Invalid grounding score')
        summary[task] = {'score': value, 'count': count, 'metric': 'refcoco_ACC@0.5,none',
                         'prediction_file': str(samples[0]), 'prediction_sha256': file_sha(samples[0]),
                         'score_file': str(paths[0]), 'score_sha256': file_sha(paths[0])}
    return summary


def summarize_intern_ground(output, tasks):
    summaries = list(output.glob('*.txt'))
    if len(summaries) != 1: raise ValueError('Missing/ambiguous Intern native summary')
    parsed = {}
    for line in summaries[0].read_text().splitlines():
        record = ast.literal_eval(line)
        name = record[1]
        if name in parsed: raise ValueError('Duplicate Intern summary task')
        parsed[name] = float(record[2].split(':', 1)[1])
    summary = {}
    for task in tasks:
        native = INTERN_TASKS[task]
        predictions = list(output.glob(native+'_*.json'))
        if len(predictions) != 1: raise ValueError('Missing/ambiguous Intern predictions')
        rows = json.loads(predictions[0].read_text())
        if len(rows) != GROUND_COUNTS['internvl'][task]: raise ValueError('Wrong Intern expression count')
        if any(not isinstance(x.get('answer'), str) or any(e in x['answer'] for e in ERRORS) for x in rows):
            raise ValueError('Invalid Intern prediction')
        score = 100*parsed[native]
        if not math.isfinite(score) or not 0 <= score <= 100: raise ValueError('Invalid Intern score')
        summary[task] = {'score': score, 'count': len(rows), 'metric': 'Precision @ 1',
                         'prediction_file': str(predictions[0]), 'prediction_sha256': file_sha(predictions[0]),
                         'score_file': str(summaries[0]), 'score_sha256': file_sha(summaries[0])}
    return summary


def execute_native(spec, tasks, root, output, rank):
    family, route, name = spec['family'], spec['route'], spec['id']
    base = Path(os.environ['CCR_WORKSPACE']).resolve()
    project = base/('MLLMerging' if family == 'qwen' else 'MLLMerging_official_latest')
    activity = output/f'tensor_activity_rank{rank}.json'
    if tasks[0] in QA_COUNTS:
        project = project/'VLMEvalKit'
        sys.path.insert(0, str(project)); os.chdir(project)
        import vlmeval.vlm
        if family == 'qwen':
            from vlmeval.vlm.qwen2_vl.model import Qwen2VLChat as Native
            kwargs = {'model_path': route.get('checkpoint_view', route['anchor']), 'min_pixels': 200704, 'max_pixels': 1003520}
        else:
            from vlmeval.vlm.internvl_chat import InternVLChat as Native
            kwargs = {'model_path': route['anchor'], 'version': 'V2.0'}
        class FrozenRoute(Native):
            def __init__(self):
                super().__init__(**kwargs)
                apply_runtime_route(self.model, route, activity)
        vlmeval.vlm.CCRFrozenNativeRoute = FrozenRoute
        classes = {'MathVista_MINI': 'MathVista', 'MathVision_MINI': 'MathVision', 'VizWiz': 'VizWiz'}
        cfg = {'model': {name: {'class': 'CCRFrozenNativeRoute'}},
               'data': {t: {'class': classes.get(t, 'ImageVQADataset'), 'dataset': t} for t in tasks}}
        config_path = output/f'native_config_rank{rank}.json'; write(config_path, cfg)
        sys.argv = [str(project/'run.py'), '--config', str(config_path), '--work-dir', str(output/'outputs'),
                    '--judge', 'gpt-4o-mini-2024-07-18']
        runpy.run_path(str(project/'run.py'), run_name='__main__')
        return summarize_qa(output/'outputs', name, tasks) if rank == 0 else None
    if family == 'qwen':
        project = project/'lmms-eval'
        sys.path.insert(0, str(project)); os.chdir(project)
        from lmms_eval.models.qwen2_vl import Qwen2_VL
        original = install_qwen_loader_hook(Qwen2_VL, route, activity)
        native = [QWEN_TASKS[t] for t in tasks]
        loader = Path(__file__).with_name('offline_lmms.py')
        sys.argv = [str(loader), '--model', 'qwen2_vl', '--model_args',
                    'pretrained='+route.get('checkpoint_view', route['anchor']), '--tasks', ','.join(native),
                    '--batch_size', '1', '--log_samples', '--log_samples_suffix', name,
                    '--output_path', str(output/'outputs')]
        try: runpy.run_path(str(loader), run_name='__main__')
        finally: Qwen2_VL.__init__ = original
        return summarize_qwen_ground(output/'outputs', tasks) if rank == 0 else None
    project = project/'InternVL/internvl_chat'
    sys.path.insert(0, str(project)); os.chdir(project)
    import internvl.model
    original = install_intern_loader_hook(internvl.model, route, activity)
    sys.argv = [str(project/'eval/refcoco/evaluate_grounding.py'), '--checkpoint', route['anchor'],
                '--datasets', ','.join(INTERN_TASKS[t] for t in tasks), '--dynamic', '--out-dir', str(output/'outputs')]
    try: runpy.run_path(str(project/'eval/refcoco/evaluate_grounding.py'), run_name='__main__')
    finally: internvl.model.load_model_and_tokenizer = original
    return summarize_intern_ground(output/'outputs', tasks) if rank == 0 else None



def final_output(root, run_id, attempt):
    output = root/'final'/run_id
    if attempt is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', attempt):
            raise ValueError('Unsafe attempt name')
        output = output/'attempts'/attempt
    return output


def native_seed_metadata(spec, tasks):
    if spec['family'] == 'qwen' and all(task in GROUND for task in tasks):
        return {'python_random': 0, 'numpy': 1234, 'torch': 1234, 'fewshot': 1234,
                'source': 'LMMS CLI native defaults; no --seed override'}
    return {'source': 'native entrypoint defaults; no seed override by this runner'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--promotion', required=True, type=Path)
    p.add_argument('--sha256', required=True, help='Frozen promotion checksum')
    p.add_argument('--validate-only', action='store_true', help='No model/native imports, output or GPU calls')
    p.add_argument('--attempt', help='Unique retry directory under final/ID/attempts; existing outputs stay intact')
    p.add_argument('--launch-token', help='Unique nonce shared by every distributed rank in this invocation')
    args = p.parse_args()
    faulthandler.enable(all_threads=True)
    root = args.root.resolve()
    args.sha256 = args.sha256.lower()
    if file_sha(args.promotion) != args.sha256: raise ValueError('Promotion bytes differ from frozen hash')
    spec = json.loads(args.promotion.read_text()); tasks = validate_promotion(spec)
    for path, digest in spec.get('code_sha256', {}).items():
        if file_sha(path) != digest: raise ValueError('Frozen code differs: '+path)
    if args.validate_only:
        print(json.dumps({'validated': True, 'family': spec['family'], 'tasks': tasks,
                          'expected_counts': {t: QA_COUNTS[t] if t in QA_COUNTS else GROUND_COUNTS[spec['family']][t] for t in tasks},
                          'model_loaded': False, 'gpu_called': False}))
        return
    sys.path.insert(0, str(root))
    os.environ.update(LMUData=str(Path(os.environ['CCR_WORKSPACE']).resolve()/'LMUData'), HF_HOME=str(Path(os.environ['CCR_WORKSPACE']).resolve()/'hf_cache'),
        HF_DATASETS_CACHE=str(Path(os.environ['CCR_WORKSPACE']).resolve()/'hf_cache/datasets'), HF_HUB_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false')
    has_key = load_judge_environment(Path(os.environ['CCR_WORKSPACE']).resolve())
    if any(t in CATEGORIES for t in tasks) and not has_key: raise RuntimeError('Math judge credential missing')
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1 and not args.launch_token: raise ValueError('Distributed invocation requires unique --launch-token')
    output = final_output(root, spec['id'], args.attempt)
    seed_metadata = native_seed_metadata(spec, tasks)
    marker = output/'started.json'
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        write(marker, {'state': 'running', 'promotion_sha256': args.sha256, 'pid': os.getpid(),
                       'launch_token': args.launch_token, 'runner_sha256': file_sha(__file__), 'native_seed_policy': seed_metadata, 'attempt': args.attempt, 'spec': spec})
    else:
        deadline = time.monotonic()+60
        while not marker.exists() or json.loads(marker.read_text()).get('launch_token') != args.launch_token:
            if time.monotonic() > deadline: raise RuntimeError('Rank0 did not claim a fresh final directory')
            time.sleep(.1)
        if json.loads(marker.read_text())['promotion_sha256'] != args.sha256:
            raise RuntimeError('Rank0 promotion differs')
        if (output/'complete.json').exists() or (output/'failed.json').exists():
            raise RuntimeError('Final invocation was already consumed')
    try:
        summary = execute_native(spec, tasks, root, output, rank)
        if rank == 0: write(output/'complete.json', {'state': 'complete', 'promotion_sha256': args.sha256, 'native_seed_policy': seed_metadata, 'attempt': args.attempt, 'scores': summary})
    except BaseException as exc:
        if rank == 0: write(output/'failed.json', {'state': 'failed_consumed', 'error_type': type(exc).__name__})
        raise


if __name__ == '__main__': main()
