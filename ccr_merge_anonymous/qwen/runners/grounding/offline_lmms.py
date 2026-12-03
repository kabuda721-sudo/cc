"""Load the original cached RefCOCO Arrow splits without Hub metadata lookup.

The current datasets installation cannot resolve the older Hub cache metadata.
Only dataset loading is adapted; prompts, model, generation, metrics, and native
answer expansion continue to come from the original lmms-eval checkout.
"""
import os
from pathlib import Path
import runpy
import sys

import datasets

CACHE = Path(os.environ['CCR_WORKSPACE']).resolve() / 'hf_cache/datasets'
CACHED = {
    'lmms-lab/RefCOCO': ('lmms-lab___ref_coco', 'ref_coco', 8811),
    'lmms-lab/RefCOCOplus': ('lmms-lab___ref_coc_oplus', 'ref_coc_oplus', 3805),
    'lmms-lab/RefCOCOg': ('lmms-lab___ref_coc_og', 'ref_coc_og', 7573),
}
native_load = datasets.load_dataset


def load_cached_dataset(path=None, name=None, **kwargs):
    if path not in CACHED:
        return native_load(path=path, name=name, **kwargs)
    assert name in (None, 'default'), (path, name)
    directory, prefix, expected_rows = CACHED[path]
    infos = list((CACHE / directory).glob('default/0.0.0/*/dataset_info.json'))
    assert len(infos) == 1, f'Ambiguous/missing original cache: {path}'
    files = sorted(infos[0].parent.glob(prefix + '-val*.arrow'))
    assert files, path
    parts = [datasets.Dataset.from_file(str(f)) for f in files]
    data = parts[0] if len(parts) == 1 else datasets.concatenate_datasets(parts)
    assert len(data) == expected_rows, (path, len(data), expected_rows)
    print(f'[Original cached Arrow] {path}: {len(data)} val rows, {len(files)} shards', flush=True)
    split = kwargs.get('split')
    if split is not None:
        assert split == 'val'
        return data
    return datasets.DatasetDict(val=data)


if __name__ == '__main__':
    datasets.load_dataset = load_cached_dataset
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_module('lmms_eval', run_name='__main__')
