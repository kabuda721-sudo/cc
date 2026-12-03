import os
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


V25 = (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v25_layerwise")
GEO = Path(os.environ["GEO_PATH"])

OUTS = {
    "v59": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v59_geo_l00_l01_attn"),
    "v60": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v60_geo_l00_l02_attn"),
    "v61": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v61_geo_l00_l03_attn_pair"),
    "v62": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v62_geo_l00_l01_l02_attn"),
    "v63": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v63_geo_l00_l03_no_q"),
    "v64": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v64_geo_l00_l03_no_k"),
    "v65": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v65_geo_l00_l03_no_v"),
    "v66": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v66_geo_l00_l03_no_o"),
}


def get_layer_idx(name: str):
    m = re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_attn_proj(name: str):
    lname = name.lower()
    return any(x in lname for x in ["q_proj", "k_proj", "v_proj", "o_proj"])


def has_proj(name: str, proj: str):
    return proj in name.lower()


def should_transplant(version: str, name: str):
    layer = get_layer_idx(name)
    if layer is None:
        return False

    lname = name.lower()

    # A. layer-combination causal scan
    if version == "v59":
        return layer in [0, 1] and is_attn_proj(name)
    if version == "v60":
        return layer in [0, 2] and is_attn_proj(name)
    if version == "v61":
        return layer in [0, 3] and is_attn_proj(name)
    if version == "v62":
        return layer in [0, 1, 2] and is_attn_proj(name)

    # B. projection ablation from v43 = layers 0-3 all attention
    if not (0 <= layer <= 3):
        return False

    if version == "v63":
        return is_attn_proj(name) and ("q_proj" not in lname)
    if version == "v64":
        return is_attn_proj(name) and ("k_proj" not in lname)
    if version == "v65":
        return is_attn_proj(name) and ("v_proj" not in lname)
    if version == "v66":
        return is_attn_proj(name) and ("o_proj" not in lname)

    return False


def copy_side_files(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)
        elif item.is_dir():
            if item.name == ".cache":
                continue
            target = dst / item.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)


def build_one(version: str, out_dir: Path):
    print("=" * 100)
    print(f"Building {version}: {out_dir}")
    print("=" * 100)

    out_dir.mkdir(parents=True, exist_ok=True)
    copy_side_files(V25, out_dir)

    shards = sorted(V25.glob("*.safetensors"))
    assert shards, f"No safetensors found in {V25}"

    changed = 0
    total = 0

    for s in shards:
        print(f"[{version}] processing {s.name}")

        d25 = load_file(str(s), device="cpu")
        dgeo = load_file(str(GEO / s.name), device="cpu")

        out = {}
        for name, w25 in d25.items():
            total += 1
            wg = dgeo.get(name, None)

            if wg is not None and wg.shape == w25.shape and torch.is_floating_point(w25) and should_transplant(version, name):
                out[name] = wg
                changed += 1
            else:
                out[name] = w25

        save_file(out, str(out_dir / s.name), metadata={"format": "pt"})

        del d25, dgeo, out

    print(f"[DONE] {version}: changed tensors {changed}/{total}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build one archived checkpoint recipe on CPU.")
    parser.add_argument("version", choices=tuple(OUTS))
    parser.add_argument("output", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    build_one(args.version, output)


if __name__ == "__main__":
    main()
