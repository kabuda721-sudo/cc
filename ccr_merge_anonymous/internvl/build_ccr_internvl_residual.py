import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


EXCLUDE_PATTERNS = [
    r"vision_model\.",
    r"language_model\.lm_head\.",
    r"language_model\.model\.embed_tokens\.",
    r"\.norm\.",
    r"\.bias$",
]


def excluded(key: str) -> bool:
    return any(re.search(p, key) for p in EXCLUDE_PATTERNS)


def parse_layers(text: str):
    # "0-3" -> {0,1,2,3}; "0,1,2" -> {0,1,2}
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def match_scope(key: str, tensor: torch.Tensor, scope: str, layers=None) -> bool:
    if key not in key:
        return False

    if excluded(key):
        return False

    # only merge matrix-like weights by default
    if tensor.ndim != 2:
        return False

    # all mergeable 2D non-excluded weights
    if scope == "all_mergeable":
        return True

    # all LLM transformer 2D weights
    if scope == "llm_all":
        return key.startswith("language_model.model.layers.")

    # all attention weights in selected/all layers
    if scope in {"attn_all", "attn_layers"}:
        m = re.match(r"language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$", key)
        if not m:
            return False
        if scope == "attn_all":
            return True
        return int(m.group(1)) in layers

    # all MLP weights in selected/all layers
    if scope in {"mlp_all", "mlp_layers"}:
        m = re.match(r"language_model\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$", key)
        if not m:
            return False
        if scope == "mlp_all":
            return True
        return int(m.group(1)) in layers

    # InternVL projector / mlp1, if changed
    if scope == "projector":
        return key.startswith("mlp1.")

    raise ValueError(f"Unknown scope: {scope}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scope", required=True,
                    choices=[
                        "all_mergeable",
                        "llm_all",
                        "attn_all",
                        "attn_layers",
                        "mlp_all",
                        "mlp_layers",
                        "projector",
                    ])
    ap.add_argument("--layers", default="0-3")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    anchor_dir = Path(args.anchor)
    source_dir = Path(args.source)
    output_dir = Path(args.output)

    anchor_file = anchor_dir / "model.safetensors"
    source_file = source_dir / "model.safetensors"

    assert anchor_file.exists(), f"missing {anchor_file}"
    assert source_file.exists(), f"missing {source_file}"

    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(anchor_dir, output_dir)

    print(f"[Load] anchor: {anchor_file}")
    anchor_sd = load_file(str(anchor_file), device="cpu")
    print(f"[Load] source: {source_file}")
    source_sd = load_file(str(source_file), device="cpu")

    layers = parse_layers(args.layers)

    changed = []
    bank_bytes = 0
    max_abs_delta = 0.0

    merged_sd = {}
    for k, v in anchor_sd.items():
        if k in source_sd and source_sd[k].shape == v.shape and match_scope(k, v, args.scope, layers):
            delta = source_sd[k].float() - v.float()
            new_v = (v.float() + args.alpha * delta).to(v.dtype)
            merged_sd[k] = new_v
            changed.append(k)
            bank_bytes += delta.numel() * 2  # fp16 residual estimate
            if delta.numel() > 0:
                max_abs_delta = max(max_abs_delta, float(delta.abs().max()))
        else:
            merged_sd[k] = v

    save_file(merged_sd, str(output_dir / "model.safetensors"))

    meta = {
        "anchor": str(anchor_dir),
        "source": str(source_dir),
        "output": str(output_dir),
        "scope": args.scope,
        "layers": args.layers,
        "alpha": args.alpha,
        "num_changed_tensors": len(changed),
        "estimated_residual_bank_mb_fp16": bank_bytes / 1024 / 1024,
        "max_abs_delta": max_abs_delta,
        "changed_keys_head": changed[:30],
    }
    with open(output_dir / "ccr_v4_residual_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[Done]")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
