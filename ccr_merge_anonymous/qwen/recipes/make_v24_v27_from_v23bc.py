import os
import re
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


V23B = (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v23b_fullinterp_beta060")
V23C = (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v23c_fullinterp_beta050")

OUTS = {
    "v24": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v24_global_beta048"),
    "v25": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v25_layerwise"),
    "v26": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v26_modulewise"),
    "v27": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v27_sparse_modulewise"),
}


def get_layer_idx(name: str):
    # Qwen/Qwen2 style: model.layers.0.self_attn.q_proj.weight
    m = re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    return None


def beta_to_scale(beta: float) -> float:
    # v23c = beta 0.50, v23b = beta 0.60
    return (beta - 0.50) / 0.10


def scale_for_key(version: str, name: str) -> float:
    lname = name.lower()

    # Rotary/cache-like tensors should not be changed
    if "rotary" in lname or "inv_freq" in lname:
        return 0.0

    if version == "v24":
        # Minimal effective global recovery: beta=0.48
        return beta_to_scale(0.48)

    if version == "v25":
        # Layer-wise recovery
        layer = get_layer_idx(name)
        if layer is None:
            return 0.0  # keep v23c for non-layer tensors

        if layer <= 8:
            beta = 0.47   # protect early alignment / OCR / grounding
        elif layer <= 18:
            beta = 0.50   # keep v23c in middle layers
        else:
            beta = 0.53   # slightly strengthen late reasoning layers
        return beta_to_scale(beta)

    if version == "v26":
        # Module-wise recovery
        if "visual" in lname or "vision" in lname:
            return beta_to_scale(0.48)

        if any(x in lname for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            return beta_to_scale(0.53)

        if "gate_proj" in lname or "up_proj" in lname:
            return beta_to_scale(0.46)

        if "down_proj" in lname:
            return beta_to_scale(0.49)

        # norm/embed/lm_head and others: keep v23c
        return 0.0

    if version == "v27":
        # Sparse module-wise recovery
        # Similar to v26, but later we sparsify the actual update.
        if "visual" in lname or "vision" in lname:
            return beta_to_scale(0.48)

        layer = get_layer_idx(name)

        if any(x in lname for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            if layer is not None and layer >= 18:
                return beta_to_scale(0.54)
            return beta_to_scale(0.52)

        if "gate_proj" in lname or "up_proj" in lname:
            return beta_to_scale(0.47)

        if "down_proj" in lname:
            return beta_to_scale(0.49)

        return 0.0

    raise ValueError(f"Unknown version: {version}")


def keep_ratio_for_key(version: str, name: str, scale: float) -> float:
    if version != "v27" or abs(scale) < 1e-12:
        return 1.0

    lname = name.lower()

    if any(x in lname for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
        return 0.60

    if "gate_proj" in lname or "up_proj" in lname or "down_proj" in lname:
        return 0.50

    if "visual" in lname or "vision" in lname:
        return 0.50

    return 1.0


def apply_update(name: str, tb: torch.Tensor, tc: torch.Tensor, version: str) -> torch.Tensor:
    # Copy v23c for non-float tensors or mismatched shapes
    if (not torch.is_floating_point(tc)) or tb.shape != tc.shape:
        return tc

    scale = scale_for_key(version, name)
    if abs(scale) < 1e-12:
        return tc

    orig_dtype = tc.dtype
    diff = tb.float() - tc.float()
    update = scale * diff

    keep_ratio = keep_ratio_for_key(version, name, scale)
    if keep_ratio < 1.0 and diff.numel() >= 2048:
        flat = diff.abs().flatten()
        # keep top keep_ratio by absolute delta
        kth = int(max(1, min(flat.numel(), (1.0 - keep_ratio) * flat.numel())))
        thresh = flat.kthvalue(kth).values
        mask = diff.abs() >= thresh
        update = update * mask

    out = tc.float() + update
    return out.to(orig_dtype)


def copy_side_files(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)
        elif item.is_dir():
            if item.name in [".cache"]:
                continue
            target = dst / item.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)


def build_one(version: str, out_dir: Path):
    print("=" * 100)
    print(f"Building {version}: {out_dir}")
    print("=" * 100)

    assert V23B.exists(), f"V23B path not found: {V23B}"
    assert V23C.exists(), f"V23C path not found: {V23C}"

    if out_dir.exists():
        print(f"[WARN] output exists, will overwrite safetensor shards: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    copy_side_files(V23C, out_dir)

    c_shards = sorted(V23C.glob("*.safetensors"))
    if not c_shards:
        raise RuntimeError(f"No safetensors found in {V23C}")

    for c_shard in c_shards:
        b_shard = V23B / c_shard.name
        assert b_shard.exists(), f"Corresponding v23b shard not found: {b_shard}"

        print(f"[{version}] processing shard: {c_shard.name}")
        tc_dict = load_file(str(c_shard), device="cpu")
        tb_dict = load_file(str(b_shard), device="cpu")

        out_dict = {}
        for name, tc in tc_dict.items():
            if name not in tb_dict:
                out_dict[name] = tc
                continue
            tb = tb_dict[name]
            out_dict[name] = apply_update(name, tb, tc, version)

        save_file(out_dict, str(out_dir / c_shard.name), metadata={"format": "pt"})

        del tc_dict, tb_dict, out_dict

    print(f"[DONE] {version}: {out_dir}")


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
