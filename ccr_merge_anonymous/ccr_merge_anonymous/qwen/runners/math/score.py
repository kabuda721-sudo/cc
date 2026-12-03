"""Evaluate Qwen math with the native judge and the frozen category macro."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

MODEL = 'gpt-4o-mini-2024-07-18'
TASKS = {
    'MathVista_MINI': (1000, 'Task&Skill', ('geometry reasoning', 'algebraic reasoning', 'geometry problem solving')),
    'MathVision_MINI': (304, 'Subject', ('metric geometry - angle', 'metric geometry - area',
                                      'metric geometry - length', 'solid geometry')),
}


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(task, source, output):
    workspace = Path(os.environ['CCR_WORKSPACE']).resolve(strict=True)
    for protected in (workspace / 'LMUData', workspace / 'hf_cache', workspace / 'MLLMerging'):
        if output.is_relative_to(protected.resolve()):
            raise ValueError('Choose an output outside the external data, cache, and evaluator/model trees')
    if not os.environ.get('OPENAI_API_KEY') or not os.environ.get('OPENAI_API_BASE'):
        raise ValueError('Set OPENAI_API_KEY and an authorized OPENAI_API_BASE via the environment')
    endpoint = os.environ['OPENAI_API_BASE']
    if endpoint == 'OFFICIAL':
        endpoint = 'https://api.openai.com/v1/chat/completions'
    count, category_key, categories = TASKS[task]
    source = source.resolve(strict=True)
    if source.suffix != '.xlsx':
        raise ValueError('Expected the native .xlsx prediction workbook')
    output.mkdir(parents=True, exist_ok=False)
    work = output / 'scratch'
    work.mkdir()
    dest = output / source.name
    source_sha = file_sha(source)
    shutil.copyfile(source, dest)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      LMUData=str(workspace / 'LMUData'), TOKENIZERS_PARALLELISM='false',
                      TMPDIR=str(work), PYTHONDONTWRITEBYTECODE='1')
    for key in ('LOCAL_LLM', 'FORCE_LOCAL'):
        os.environ.pop(key, None)
    import dotenv
    import requests

    dotenv.dotenv_values = lambda *args, **kwargs: {}
    dotenv.load_dotenv = lambda *args, **kwargs: False
    request = requests.sessions.Session.request

    def restricted_request(session, method, url, *args, **kwargs):
        if method.upper() != 'POST' or url != endpoint:
            raise PermissionError('Nonjudge HTTP blocked')
        kwargs['allow_redirects'] = False
        return request(session, method, url, *args, **kwargs)

    requests.sessions.Session.request = restricted_request
    sys.path.insert(0, str(workspace / 'MLLMerging/VLMEvalKit'))
    import pandas as pd
    from vlmeval.dataset.image_vqa import MathVista, MathVision
    from vlmeval.smp import load

    pred = pd.read_excel(dest)
    expected = pd.read_csv(workspace / 'LMUData' / f'{task}.tsv', sep='\t', usecols=['index'])
    if len(pred) != count or not pred['index'].is_unique or set(pred['index'].map(str)) != set(expected['index'].map(str)):
        raise ValueError('Native math IDs or row count differ')
    cls = MathVista if task == 'MathVista_MINI' else MathVision
    table = cls.evaluate(str(dest), model=MODEL, nproc=4)
    scored = load(str(dest.with_name(dest.stem + '_' + MODEL + '.xlsx')))
    # This cache was written by the native evaluator in a fresh output directory.
    cached = load(str(dest.with_name(dest.stem + '_' + MODEL + '.pkl')))
    if (len(scored) != count or not scored['index'].is_unique or list(scored['index']) != list(pred['index'])
            or set(cached) != set(pred['index']) or not scored['log'].isin(['Succeed', 'Prefetch succeed']).all()
            or scored['res'].isna().any() or file_sha(source) != source_sha or file_sha(dest) != source_sha):
        raise ValueError('Incomplete judge results, changed predictions, or mismatched IDs')
    names = table[category_key].map(lambda name: str(name).strip().casefold())
    category_scores = {}
    for name in (*categories, 'overall'):
        entry = table.loc[names == name, 'acc']
        if len(entry) != 1:
            raise ValueError(f'Expected exactly one native category {name}')
        category_scores[name] = float(entry.iloc[0])
    result = {'task': task, 'judge': MODEL, 'count': count, 'prediction_sha256': source_sha,
              'score': sum(category_scores[k] for k in categories) / len(categories),
              'overall': category_scores.pop('overall'), 'categories': category_scores}
    (output / 'math_score.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('prediction', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = evaluate(args.task, args.prediction, args.output.resolve())
    except Exception as exc:
        print(f'Math scoring failed ({type(exc).__name__})', file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
