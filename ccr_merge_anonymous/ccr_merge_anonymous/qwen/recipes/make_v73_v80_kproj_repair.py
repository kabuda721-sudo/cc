import os
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


V25 = (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v25_layerwise")
GEO = Path(os.environ["GEO_PATH"])
V23C = (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v23c_fullinterp_beta050")

OUTS = {
    "v73": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v73_l0k_v25_l1k_geo"),
    "v74": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v74_l0k_geo_l1k_v25"),
    "v75": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v75_k_alpha025"),
    "v76": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v76_k_alpha050"),
    "v77": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v77_k_alpha075"),
    "v78": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v78_k_breadcrumb"),
    "v79": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v79_k_ties"),
    "v80": (Path(os.environ["CCR_WORKSPACE"]).resolve() / "MLLMerging/merged_models/qwen2vl_7b_capmerge_v80_k_lowsvd"),
}


def get_layer_idx(name: str):
    m = re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def proj_type(name: str):
    lname = name.lower()
    if "q_proj" in lname:
        return "q"
    if "k_proj" in lname:
        return "k"
    if "v_proj" in lname:
        return "v"
    if "o_proj" in lname:
        return "o"
    return None


def is_l01_attn(name: str):
    layer = get_layer_idx(name)
    p = proj_type(name)
    return layer in [0, 1] and p in ["q", "k", "v", "o"]


def blend(w25, wgeo, alpha: float):
    return w25.float() + alpha * (wgeo.float() - w25.float())


def kth_threshold(flat: torch.Tensor, q: float):
    n = flat.numel()
    if n == 0:
        return None
    k = int(q * n)
    k = max(1, min(k, n))
    return flat.kthvalue(k).values


def breadcrumb_delta(delta: torch.Tensor, drop_small=0.30, drop_large=0.02):
    if delta.numel() < 2048:
        return delta
    abs_d = delta.abs().flatten()
    q_low = kth_threshold(abs_d, drop_small)
    q_high = kth_threshold(abs_d, 1.0 - drop_large)
    if q_low is None or q_high is None:
        return delta
    mask = (delta.abs() >= q_low) & (delta.abs() <= q_high)
    return delta * mask


def ties_delta(name, w25, wgeo, w23c):
    d_geo = wgeo.float() - w25.float()
    d_stable = w25.float() - w23c.float()

    # 只保留稳定方向足够明显、且符号一致的位置
    thresh = d_stable.abs().mean()
    stable_mask = d_stable.abs() > thresh
    sign_mask = torch.sign(d_geo) == torch.sign(d_stable)
    return d_geo * stable_mask * sign_mask


def low_svd_delta(delta: torch.Tensor, rank=4):
    # 只对二维矩阵做 SVD；其他张量直接返回原 delta
    if delta.ndim != 2:
        return delta
    if min(delta.shape) <= rank:
        return delta

    # 用 float32 CPU SVD，模型只有少数 early k_proj，能接受
    try:
        U, S, Vh = torch.linalg.svd(delta.float(), full_matrices=False)
        return (U[:, :rank] * S[:rank]) @ Vh[:rank, :]
    except Exception as e:
        print("SVD failed, fallback to original delta:", e)
        return delta


def apply_update(version: str, name: str, w25, wgeo, w23c):
    if not torch.is_floating_point(w25):
        return w25
    if wgeo is None or wgeo.shape != w25.shape:
        return w25
    if not is_l01_attn(name):
        return w25

    layer = get_layer_idx(name)
    p = proj_type(name)
    orig_dtype = w25.dtype

    # 默认 v59：L0+L1 q/k/v/o 全 geo
    # 然后只对 k_proj 做精细修复
    if p in ["q", "v", "o"]:
        return wgeo.to(orig_dtype)

    # p == k
    if version == "v73":
        # L0 k 回拉，L1 k geo
        out = w25.float() if layer == 0 else wgeo.float()

    elif version == "v74":
        # L1 k 回拉，L0 k geo
        out = w25.float() if layer == 1 else wgeo.float()

    elif version == "v75":
        out = blend(w25, wgeo, 0.25)

    elif version == "v76":
        out = blend(w25, wgeo, 0.50)

    elif version == "v77":
        out = blend(w25, wgeo, 0.75)

    elif version == "v78":
        d = wgeo.float() - w25.float()
        d = breadcrumb_delta(d, drop_small=0.30, drop_large=0.02)
        out = w25.float() + d

    elif version == "v79":
        if w23c is None or w23c.shape != w25.shape:
            out = w25.float()
        else:
            d = ties_delta(name, w25, wgeo, w23c)
            out = w25.float() + d

    elif version == "v80":
        d = wgeo.float() - w25.float()
        d = low_svd_delta(d, rank=4)
        out = w25.float() + d

    else:
        raise ValueError(version)

    return out.to(orig_dtype)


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
        d23c = load_file(str(V23C / s.name), device="cpu") if V23C.exists() else {}

        out = {}
        for name, w25 in d25.items():
            total += 1
            before = w25
            after = apply_update(version, name, w25, dgeo.get(name, None), d23c.get(name, None))
            out[name] = after
            if after is not before:
                changed += 1

        save_file(out, str(out_dir / s.name), metadata={"format": "pt"})

        del d25, dgeo, d23c, out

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
