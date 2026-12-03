"""External locations and SHA-256 pins from the recorded full-split runs."""
import os
from pathlib import Path


def path(key, default):
    return Path(os.environ.get(key) or default).expanduser().resolve()


WORKSPACE = path('CCR_WORKSPACE', Path.cwd())
KIT = path('CCR_VLMEVALKIT', WORKSPACE / 'MLLMerging_official_latest/VLMEvalKit')
MODEL = path('CCR_INTERNVL_CHAT', WORKSPACE / 'MLLMerging_official_latest/InternVL/internvl_chat')
DATA = path('CCR_LMU_DATA', WORKSPACE / 'LMUData')
CACHE = path('CCR_HF_CACHE', WORKSPACE / 'hf_cache')
MATHVISTA_CHECKPOINT_REL = 'ccr_v4_models/ccr_v4_internvl_math_l05_allmerge'
OUTPUT = path('CCR_INTERNVL_OUTPUT', Path.cwd() / 'internvl_outputs')
MATHVISTA_BUILD_DIR = path('CCR_MATHVISTA_BUILD_DIR', OUTPUT / 'checkpoints' / Path(MATHVISTA_CHECKPOINT_REL).name)
MATHVISTA_CHECKPOINT = path('CCR_MATHVISTA_CHECKPOINT', MATHVISTA_BUILD_DIR if MATHVISTA_BUILD_DIR.is_dir() else MODEL / MATHVISTA_CHECKPOINT_REL)
LOCKS = path('CCR_GPU_LOCK_DIR', OUTPUT / 'locks')

BASE_PINS = {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
 ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
 ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
 ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
 ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
 ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be'}

TASK_PINS = {'VizWiz': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
            ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
            ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
            ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
            ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
            ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
            ('MODEL', 'experts/InternVL2_5-1B_VQA/model.safetensors'): 'a7004af1b2b6122306d175ee7221bdff3dc1f6526bdaa49a531058821ebdd99e',
            ('DATA', 'VizWiz.tsv'): 'ac6ea10761e42477d4f06cef9d31137382bf4811f0afe1986bac131732c98c5c'},
 'GQA_TestDev_Balanced': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                          ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                          ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                          ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                          ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                          ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                          ('MODEL', 'experts/InternVL2_5-1B_VQA/model.safetensors'): 'a7004af1b2b6122306d175ee7221bdff3dc1f6526bdaa49a531058821ebdd99e',
                          ('DATA', 'GQA_TestDev_Balanced.tsv'): '1736fe1a0089a5730d5bf52897115ef5e6b086812615d264cc08c1f7dd65edff'},
 'MathVista_MINI': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                    ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                    ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                    ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                    ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                    ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                    ('MODEL', 'merged_model_lambda05/model.safetensors'): 'c7025ba9e90fc159dbe6185f300664f067794a09f038b8ef38b957dfc2c6e08a',
                    ('DATA', 'MathVista_MINI.tsv'): '876bc02fce10e4d2a13c1cf4fc02226daf8c039599f85725c05c5ef4996dc455',
                    ('MODEL', 'ccr_v4_models/ccr_v4_internvl_math_l05_allmerge/model.safetensors'): '791bb8e77c1555d486e579332993e406b81d08204979b12dbc277e84b16165ad'},
 'MathVision_MINI': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                     ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                     ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                     ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                     ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                     ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                     ('MODEL', 'merged_model_lambda03/model.safetensors'): '10e6e4303bddd8f859b8b288611d77928f13171275a19ed9371177aaae2016bd',
                     ('DATA', 'MathVision_MINI.tsv'): 'b8ae07d465d1b8fa15190de5248b9a76d72dd4f6a4f79ff9a3e5caf60a87da8f'},
 'ChartQA_TEST': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                  ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                  ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                  ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                  ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                  ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                  ('MODEL', 'experts/InternVL2_5-1B_Chart/model.safetensors'): 'a8be526e1b89ec0675d41495944c7c89c4847ea51cb7003d6035fd920bd3fa90'},
 'TextVQA_VAL': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                 ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                 ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                 ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                 ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                 ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                 ('MODEL', 'experts/InternVL2_5-1B_OCR/model.safetensors'): '39ec81f808047b8d961cecf9fa3ef57dec0154fb99659eae6d97b8de6e96ee32',
                 ('DATA', 'TextVQA_VAL.tsv'): 'f9bd2e1518185f678a60b9a31fea5655f7533704fa7d7c9b3775bf0ca2a6b8d0'},
 'OCRVQA_TESTCORE': {('KIT', 'run.py'): 'b1b591919516bf5d82010a8031474197411237badd5608d076de4e9cb8744a77',
                     ('KIT', 'vlmeval/vlm/internvl/internvl_chat.py'): 'fd5c76274a10e7fb9c15bc82a12152153fbfa0a439c53e58eb4887f7de926d17',
                     ('KIT', 'vlmeval/dataset/image_vqa.py'): '22f8134724cdef22f4e83d2a7d20b8776166a65b64a21118ad1ee85f06b59cae',
                     ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                     ('MODEL', 'ccr_v4_models/ccr_v4_internvl_chart_expert_mlp_all/model.safetensors'): 'eeb24c84e0df585469b3663138dc20ce539c4f0e08858f881d1f44f3ee678241',
                     ('DATA', 'ChartQA_TEST.tsv'): '943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be',
                     ('MODEL', 'experts/InternVL2_5-1B_OCR/model.safetensors'): '39ec81f808047b8d961cecf9fa3ef57dec0154fb99659eae6d97b8de6e96ee32',
                     ('DATA', 'OCRVQA_TESTCORE.tsv'): 'eb989e3c8429f4733195c8c5c4b4cd860178768d9bc528b3aa37571c65c89f0d'},
 'refcoco_val': {('MODEL', 'eval/refcoco/evaluate_grounding.py'): '2df42c2838c1e7dc185882858667f5d1b3c19fa9108da5984e85299b7c6f69a5',
                 ('MODEL', 'internvl/model/__init__.py'): 'a91b757c6559d00213b0dbf4528c3818e68a4c73dcc26e469923e23aa3a7b99a',
                 ('MODEL', 'data/refcoco/refcoco_val.jsonl'): 'b12b1364dd16f0922a1b59fe538e4a2e4a7e5474f679382d8d335a468be13f29',
                 ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                 ('MODEL', 'experts/InternVL2_5-1B_Grounding/model.safetensors'): '0877dfb32bc391dbae68eac55e8cdc9807d4bf26185f49f4624fe4dc985132cf',
                 ('MODEL', 'internvl/model/internvl_chat/configuration_intern_vit.py'): '22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8',
                 ('MODEL', 'internvl/model/internvl_chat/__init__.py'): '0ac4c4487dfa9bba1a23b88af891ba28bd7754cdd68824d777e7deea111d6b7b',
                 ('MODEL', 'internvl/model/internvl_chat/modeling_intern_vit.py'): '619c2b96987bf45018a32d8abd16e7f7036995c16e1bd762c3507d58b8fdb672',
                 ('MODEL', 'internvl/model/internvl_chat/modeling_internvl_chat.py'): '9cdfcdac2b07ae9eeea2a469b3f69f88e40c04965ab17a1251846024368872f2',
                 ('MODEL', 'internvl/model/internvl_chat/configuration_internvl_chat.py'): '95afcbd5273c2782966500afaf61220c6fe7fbba5cca375ede48aeca34c542c5',
                 ('MODEL', 'merged_model_name/config.json'): '5023eabe5f300c91047f4a8f1e3f41f549b8a7b6b7c8bacfa382a241071663d1',
                 ('MODEL', 'experts/InternVL2_5-1B_Grounding/config.json'): '8e24bbbdbef152f67bc38db3866b17b08bfb1a68209cf8853add7c2496475dfc',
                 ('MODEL', 'internvl/train/dataset.py'): '1e0cb5c4493931d07a38c825b36283279c6f0b179bf428571daa1de969c76b2e'},
 'refcoco+_val': {('MODEL', 'eval/refcoco/evaluate_grounding.py'): '2df42c2838c1e7dc185882858667f5d1b3c19fa9108da5984e85299b7c6f69a5',
                  ('MODEL', 'internvl/model/__init__.py'): 'a91b757c6559d00213b0dbf4528c3818e68a4c73dcc26e469923e23aa3a7b99a',
                  ('MODEL', 'data/refcoco/refcoco+_val.jsonl'): 'f7e2065e7fb19123a7897313dc1311db40ce6edf0e0b9fbed11205ec4f4eee31',
                  ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                  ('MODEL', 'experts/InternVL2_5-1B_Grounding/model.safetensors'): '0877dfb32bc391dbae68eac55e8cdc9807d4bf26185f49f4624fe4dc985132cf',
                  ('MODEL', 'internvl/model/internvl_chat/configuration_intern_vit.py'): '22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8',
                  ('MODEL', 'internvl/model/internvl_chat/__init__.py'): '0ac4c4487dfa9bba1a23b88af891ba28bd7754cdd68824d777e7deea111d6b7b',
                  ('MODEL', 'internvl/model/internvl_chat/modeling_intern_vit.py'): '619c2b96987bf45018a32d8abd16e7f7036995c16e1bd762c3507d58b8fdb672',
                  ('MODEL', 'internvl/model/internvl_chat/modeling_internvl_chat.py'): '9cdfcdac2b07ae9eeea2a469b3f69f88e40c04965ab17a1251846024368872f2',
                  ('MODEL', 'internvl/model/internvl_chat/configuration_internvl_chat.py'): '95afcbd5273c2782966500afaf61220c6fe7fbba5cca375ede48aeca34c542c5',
                  ('MODEL', 'merged_model_name/config.json'): '5023eabe5f300c91047f4a8f1e3f41f549b8a7b6b7c8bacfa382a241071663d1',
                  ('MODEL', 'experts/InternVL2_5-1B_Grounding/config.json'): '8e24bbbdbef152f67bc38db3866b17b08bfb1a68209cf8853add7c2496475dfc',
                  ('MODEL', 'internvl/train/dataset.py'): '1e0cb5c4493931d07a38c825b36283279c6f0b179bf428571daa1de969c76b2e'},
 'refcocog_val': {('MODEL', 'eval/refcoco/evaluate_grounding.py'): '2df42c2838c1e7dc185882858667f5d1b3c19fa9108da5984e85299b7c6f69a5',
                  ('MODEL', 'internvl/model/__init__.py'): 'a91b757c6559d00213b0dbf4528c3818e68a4c73dcc26e469923e23aa3a7b99a',
                  ('MODEL', 'data/refcoco/refcocog_val.jsonl'): '81855aabc748161f9abfb22ff174b11e34a00feffb0e75e305ec9fc7b31201f6',
                  ('MODEL', 'merged_model_name/model.safetensors'): '463541bc13c99b2de5e94799fab95b921d6878f3d6adae3039ad99184eeca711',
                  ('MODEL', 'experts/InternVL2_5-1B_Grounding/model.safetensors'): '0877dfb32bc391dbae68eac55e8cdc9807d4bf26185f49f4624fe4dc985132cf',
                  ('MODEL', 'internvl/model/internvl_chat/configuration_intern_vit.py'): '22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8',
                  ('MODEL', 'internvl/model/internvl_chat/__init__.py'): '0ac4c4487dfa9bba1a23b88af891ba28bd7754cdd68824d777e7deea111d6b7b',
                  ('MODEL', 'internvl/model/internvl_chat/modeling_intern_vit.py'): '619c2b96987bf45018a32d8abd16e7f7036995c16e1bd762c3507d58b8fdb672',
                  ('MODEL', 'internvl/model/internvl_chat/modeling_internvl_chat.py'): '9cdfcdac2b07ae9eeea2a469b3f69f88e40c04965ab17a1251846024368872f2',
                  ('MODEL', 'internvl/model/internvl_chat/configuration_internvl_chat.py'): '95afcbd5273c2782966500afaf61220c6fe7fbba5cca375ede48aeca34c542c5',
                  ('MODEL', 'merged_model_name/config.json'): '5023eabe5f300c91047f4a8f1e3f41f549b8a7b6b7c8bacfa382a241071663d1',
                  ('MODEL', 'experts/InternVL2_5-1B_Grounding/config.json'): '8e24bbbdbef152f67bc38db3866b17b08bfb1a68209cf8853add7c2496475dfc',
                  ('MODEL', 'internvl/train/dataset.py'): '1e0cb5c4493931d07a38c825b36283279c6f0b179bf428571daa1de969c76b2e'}}


def resolve_pins(pins):
    roots = {'KIT': KIT, 'MODEL': MODEL, 'DATA': DATA}
    return {str((MATHVISTA_CHECKPOINT / 'model.safetensors') if root == 'MODEL' and rel == MATHVISTA_CHECKPOINT_REL + '/model.safetensors' else roots[root] / rel): digest for (root, rel), digest in pins.items()}


def frozen_preflight():
    return {
        'sha256': resolve_pins(BASE_PINS),
        'anchor_registration': {'model_path': str(MODEL / 'merged_model_name')},
        'chart_metadata': {'source': str(MODEL / 'experts/InternVL2_5-1B_Chart')},
    }


def task_pins(dataset):
    return resolve_pins(TASK_PINS[dataset])


def native_factory(checkpoint):
    from functools import partial
    from vlmeval.vlm.internvl.internvl_chat import InternVLChat

    return partial(InternVLChat, model_path=str(checkpoint), version='V2.0')
