"""Run the frozen exploratory Qwen routes on external weights and native evaluators."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from native_pins import PINS

HERE = Path(__file__).resolve().parent
ANCHOR = 'qwen2vl_7b_capmerge_v25_layerwise'
MATH_MODELS = {
    'v78': 'qwen2vl_7b_capmerge_v78_k_breadcrumb',
    'v59': 'qwen2vl_7b_capmerge_v59_geo_l00_l01_attn',
}
# Display task: native task, runner, donor/checkpoint, scope, alpha, count, run ID.
TASKS = {
    'VizWiz': ('VizWiz', 'qa_residual', 'VQA', 'mlp', 0.5, 4319, 'CCRSearchV3_VizWiz_mlp_a050'),
    'GQA': ('GQA_TestDev_Balanced', 'qa_residual', 'VQA', 'all', 1.0, 12578, 'CCRSearchV3_GQA_TestDev_Balanced_all_a100'),
    'MathVista': ('MathVista_MINI', 'math', 'v78', None, None, 1000, 'merge_cap_v78'),
    'MathVision': ('MathVision_MINI', 'math', 'v59', None, None, 304, 'merge_cap_v59'),
    'ChartQA': ('ChartQA_TEST', 'qa_chart', 'Chart', 'mlp', 0.475, 2500, 'Q0025_ChartQA_a0475'),
    'TextVQA': ('TextVQA_VAL', 'qa_anchor', None, None, None, 5000, 'RouteAnchor_TextVQA_VAL_20261113'),
    'OCRVQA': ('OCRVQA_TESTCORE', 'qa_anchor', None, None, None, 3072, 'RouteAnchor_OCRVQA_TESTCORE_20261113'),
    'RefCOCO': ('RefCOCO', 'grounding', 'Grounding', 'all', 0.8, 25080, 'QFine_RefCOCO_a080'),
    'RefCOCO+': ('RefCOCO+', 'grounding', 'Grounding', 'all', 0.875, 10758, 'Q0025_RefCOCOPlus_a0875'),
    'RefCOCOg': ('RefCOCOg', 'grounding', 'Grounding', 'all', 0.45, 14432, 'QFine_RefCOCOg_a045'),
}
GROUND_NATIVE = {'RefCOCO': 'refcoco_bbox_rec_val', 'RefCOCO+': 'refcoco+_bbox_rec_val', 'RefCOCOg': 'refcocog_bbox_rec_val'}


def check_native(workspace, runner):
    project = 'lmms-eval' if runner == 'grounding' else 'VLMEvalKit'
    for relative, digest in PINS.items():
        if Path(relative).parts[1] != project:
            continue
        path = workspace / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'External native file missing or differs from the recorded version: {path}')


def run(args):
    task, runner, donor, scope, alpha, count, run_id = TASKS[args.task]
    workspace = Path(os.environ['CCR_WORKSPACE']).resolve(strict=True)
    check_native(workspace, runner)
    model_dir = workspace / 'MLLMerging/merged_models'
    anchor = model_dir / ANCHOR
    output = args.output.resolve()
    for protected in (workspace / 'LMUData', workspace / 'hf_cache', workspace / 'MLLMerging'):
        if output.is_relative_to(protected.resolve()):
            raise SystemExit('Choose an output outside the external data, cache, and evaluator/model trees')
    source = HERE / 'runners' / runner
    env = dict(os.environ, CCR_WORKSPACE=str(workspace), PYTHONUNBUFFERED='1',
               CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONDONTWRITEBYTECODE='1')
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'FORCE_LOCAL'):
        env.pop(key, None)
    if not env.get('CUDA_VISIBLE_DEVICES') or ',' in env['CUDA_VISIBLE_DEVICES']:
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to one GPU for native inference')
    if runner == 'math':
        model = model_dir / MATH_MODELS[donor]
        if not model.is_dir():
            raise SystemExit(f'Missing registered math checkpoint: {model}')
        output.mkdir(parents=True, exist_ok=False)
        cmd = [source / 'infer.py', task, run_id, output / 'outputs']
    else:
        if not anchor.is_dir():
            raise SystemExit(f'Missing anchor checkpoint: {anchor}')
        route = {'anchor': str(anchor)}
        if donor:
            variable = f'CCR_{donor.upper()}_DONOR'
            if not os.environ.get(variable):
                raise SystemExit(f'Set {variable} to the corresponding expert checkpoint directory')
            donor_path = Path(os.environ[variable]).resolve(strict=True)
            if not donor_path.is_dir():
                raise SystemExit(f'Expert checkpoint path is not a directory: {donor_path}')
            route.update(donor=str(donor_path), scope=scope, alpha=alpha, method='linear')
            if runner in ('qa_chart', 'grounding'):
                env['CCR_EXPECTED_ALPHA'] = str(alpha)
        output.mkdir(parents=True, exist_ok=False)
        spec = {'id': run_id, 'family': 'qwen', 'authorized': True, 'tasks': [task], 'route': route}
        if runner == 'grounding':
            registration = dict(selected_tensors=196, selected_elements=6525288448,
                                expected_count=count, native_task=GROUND_NATIVE[task])
            native_settings = {'model': 'qwen2_vl', 'batch_size': 1, 'metric': 'refcoco_ACC@0.5,none'}
            spec.update(**registration, native_settings=native_settings)
            search_spec = {'anchor': route['anchor'], 'donor': route['donor'], 'native_settings': native_settings,
                           'candidates': [dict(**registration, id=run_id, task=task, scope=scope, alpha=alpha)]}
            search_path = output / 'search_spec.json'
            search_path.write_text(json.dumps(search_spec), encoding='utf-8')
            env.update(CCR_TRIAL_ROOT=str(output), CCR_NEW_MAP_CACHE=str(output / 'map_cache'),
                       CCR_SEARCH_SPEC=str(search_path))
        promotion = output / 'promotion.json'
        promotion.write_text(json.dumps(spec), encoding='utf-8')
        checksum = hashlib.sha256(promotion.read_bytes()).hexdigest()
        name = 'offline_grounding.py' if runner == 'grounding' else 'offline_runner.py'
        cmd = [source / name, '--root', output, '--promotion', promotion, '--sha256', checksum, '--attempt', 'new']
    return subprocess.run([sys.executable, '-B', *map(str, cmd)], env=env, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'External setup: CCR_WORKSPACE must contain MLLMerging/{VLMEvalKit,lmms-eval,merged_models}, '
        'LMUData, and hf_cache/datasets with native cached Arrow splits. Use CCR_VQA_DONOR, '
        'CCR_CHART_DONOR, and CCR_GROUNDING_DONOR for expert directories. '
        'Use the receipt-compatible Python environment via CCR_PYTHON. The native project files in native/ '
        'are review excerpts. The external projects must include the compatible registry, task YAML, '
        'models, datasets, and parser/scorer dependencies. Scores are selected on the evaluation splits.'))
    parser.add_argument('--list', '--dry-run', action='store_true', help='Print frozen routes without model or native imports')
    sub = parser.add_subparsers(dest='action')
    invoke = sub.add_parser('run', help='Run one native task in a fresh output directory')
    invoke.add_argument('task', choices=TASKS)
    invoke.add_argument('output', type=Path)
    scoring = sub.add_parser('score-math', help='Score fresh math predictions through the native judge', description='Requires network access and OPENAI_API_KEY and OPENAI_API_BASE in the environment for the recorded judge model.')
    scoring.add_argument('task', choices=('MathVista_MINI', 'MathVision_MINI'))
    scoring.add_argument('prediction', type=Path)
    scoring.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.list or not args.action:
        for task, (native, _, donor, scope, alpha, count, _) in TASKS.items():
            setting = f'v25 + {donor} {scope} linear alpha={alpha}' if scope else donor or 'v25 anchor'
            print(f'{task:12} {native:22} {setting:42} n={count}')
        return 0
    if not os.environ.get('CCR_WORKSPACE'):
        parser.error('CCR_WORKSPACE is required')
    if args.action == 'run':
        return run(args)
    workspace = Path(os.environ['CCR_WORKSPACE']).resolve(strict=True)
    check_native(workspace, 'math')
    judge = HERE / 'runners/math/score.py'
    return subprocess.run([sys.executable, '-B', str(judge), args.task, str(args.prediction), str(args.output)],
                          check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
