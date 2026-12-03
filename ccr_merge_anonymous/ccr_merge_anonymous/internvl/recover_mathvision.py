"""Offline audit for the recorded MathVision MLP route literal-None result."""
import argparse
import ast
import copy
import hashlib
import json
import os
import pickle
import string
from collections import defaultdict
from pathlib import Path

from runtime_paths import KIT, OUTPUT

ALLOWED = {'v5_old_ccr_01':2665, 'v5_mlp050_01':1680, 'v5_all075_01':1680,
           'v5_attn025_01':2665, 'v5_attn075_01':2665}
CATEGORIES = ['metric geometry - angle','metric geometry - area','metric geometry - length','solid geometry']
MODEL = 'gpt-4o-mini-2024-07-18'
IMAGE_VQA_SHA = '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_hashes(manifest):
    for path, expected in manifest.items():
        require(sha(path) == expected, 'artifact hash mismatch: '+str(path))


def validate_rows(path, cache, expected_indices, attempt):
    """Validate physical cells; only allow the five proven text-None cases."""
    import pandas as pd
    import openpyxl
    default = pd.read_excel(path)
    literal = pd.read_excel(path, keep_default_na=False)
    require(default['index'].is_unique and list(default['index']) == expected_indices,
            'scored index mismatch')
    require(len(set(expected_indices)) == len(expected_indices) and set(cache) == set(expected_indices),
            'cache index mismatch')
    book = openpyxl.load_workbook(path, read_only=True, data_only=False)
    try:
        cells = book.active.iter_rows(values_only=True)
        headers = next(cells)
        raw = list(cells)
        require(len(raw) == len(default), 'physical row count mismatch')
        ri, ii, li = (headers.index(n) for n in ('res','index','log'))
        rows = []
        for pos, (_, row) in enumerate(default.iterrows()):
            idx = int(row['index'])
            entry = cache[idx]
            res, log = entry['res'], entry['log']
            require(isinstance(res, str) and bool(res.strip()), 'cache response absent')
            require(log in ('Succeed','Prefetch succeed') and row['log'] == log, 'invalid judge log')
            require(raw[pos][ii] == idx and raw[pos][li] == log, 'physical index/log mismatch')
            require(isinstance(raw[pos][ri], str) and raw[pos][ri] == res, 'cache/physical cell mismatch')
            # Literal reader may infer numeric-only columns; raw string is authoritative.
            require(str(literal.iloc[pos]['res']) == res, 'cache/literal reader mismatch')
            recovered = bool(pd.isna(row['res']))
            if recovered:
                require(ALLOWED.get(attempt) == idx and res == 'None' and log == 'Succeed',
                        'unapproved NA-valued response')
            rows.append({'index':idx, 'canonical_log':log, 'cache_excel_match':True,
                         'default_res_isna':recovered, 'literal_None_recovered':recovered})
        return rows
    finally:
        book.close()


class BasicCache(pickle.Unpickler):
    def find_class(self, module, name):
        # Native track_progress caches use numpy.int64 keys.
        if (module, name) in {('numpy.core.multiarray','scalar'),
                             ('numpy._core.multiarray','scalar'), ('numpy','dtype')}:
            return super().find_class(module, name)
        raise ValueError('cache global/class forbidden')


def read_cache(path):
    with Path(path).open('rb') as f:
        value = BasicCache(f).load()
    require(isinstance(value, dict), 'cache must be dict')
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def native_functions(project):
    """Compile only unchanged pure native functions; no model/API imports."""
    import pandas as pd
    from latex2sympy2 import latex2sympy
    ns = dict(cp=copy, os=os, string=string, pd=pd, latex2sympy=latex2sympy, defaultdict=defaultdict)
    for rel, names in [
        ('vlmeval/utils/matching_util.py', {'can_infer','can_infer_option','can_infer_text'}),
        ('vlmeval/dataset/utils/mathv.py', {'list_to_dict','is_equal','post_check','MATH_V_acc'})]:
        p = project/rel
        tree = ast.parse(p.read_text())
        functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        require({n.name for n in functions} == names, 'missing native function')
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(p),'exec'), ns)
    return ns




def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    require(args.attempt.replace('_', '').isalnum(), 'invalid attempt')
    infer_dir = OUTPUT / 'math_infer_v5/MathVision_MINI' / args.attempt
    score_dir = OUTPUT / 'math_score_v1/MathVision_MINI' / args.attempt
    inference = read_json(infer_dir / 'inference_complete.json')
    require(inference['arm'] == 'mlp050' and inference['count'] == 304, 'unexpected route')
    require(sha(inference['prediction']) == inference['prediction_sha256'], 'prediction mismatch')
    prediction = Path(inference['prediction'])
    stored = score_dir / f'{prediction.stem}_{MODEL}.xlsx'
    cache_path = stored.with_suffix('.pkl')
    native_csv = stored.with_name(stored.stem + '_score.csv')
    identity = read_json(score_dir / 'input_identity.json')
    require(identity['source_sha256'] == sha(prediction) == sha(score_dir / prediction.name), 'score input mismatch')
    verify_hashes(read_json(score_dir / 'source_pins.json'))
    require(sha(KIT / 'vlmeval/dataset/image_vqa.py') == IMAGE_VQA_SHA, 'native evaluator mismatch')
    failed = read_json(score_dir / 'failed.json')
    require(failed['type'] == 'AssertionError' and failed['message'] == '', 'unexpected scorer failure')
    require(not (score_dir / 'complete.json').exists(), 'score already completed')
    tracked = [prediction, stored, cache_path, native_csv]
    before = {p: sha(p) for p in tracked}
    original = pd.read_excel(prediction)
    default = pd.read_excel(stored)
    literal = pd.read_excel(stored, keep_default_na=False)
    pd.testing.assert_frame_equal(default[original.columns], original, check_dtype=False)
    rows = validate_rows(stored, read_cache(cache_path), list(original['index']), 'v5_mlp050_01')
    recovered = [row['index'] for row in rows if row['literal_None_recovered']]
    require(recovered == [1680], 'unexpected literal-None inventory')
    namespace = native_functions(KIT)
    default_hits = [bool(namespace['post_check'](row)) for _, row in default.iterrows()]
    literal_hits = [bool(namespace['post_check'](row)) for _, row in literal.iterrows()]
    require(default_hits == literal_hits, 'literal parsing changed a native hit')
    require(not default_hits[list(original['index']).index(1680)], 'unexpected recovered hit')
    namespace['load'] = lambda _: default
    default_table = namespace['MATH_V_acc'](str(stored))
    namespace['load'] = lambda _: literal
    literal_table = namespace['MATH_V_acc'](str(stored))
    native_table = pd.read_csv(native_csv)
    for table in (literal_table, native_table):
        pd.testing.assert_frame_equal(default_table, table, check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    table = default_table.set_index(default_table['Subject'].str.strip().str.lower())
    mean = float(table.loc[CATEGORIES, 'acc'].mean())
    require(int(table.loc['overall', 'tot']) == 304 and int(table.loc['overall', 'hit']) == sum(default_hits), 'native counts differ')
    verify_hashes(before)
    result = {'task': 'MathVision', 'count': 304, 'manuscript_category_mean': mean,
              'recovered_index': 1680, 'native_csv_sha256': before[native_csv]}
    with (score_dir / 'literal_none_recovery.json').open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
