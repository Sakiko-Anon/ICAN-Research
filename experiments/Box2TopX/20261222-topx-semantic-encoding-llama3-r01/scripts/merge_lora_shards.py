#!/usr/bin/env python3
"""Exact, low-RAM shard-by-shard LoRA merge for LLM2Vec-Llama-3-8B (or Llama-3).

Merges base safetensors + MNTP LoRA + Supervised LoRA directly on disk in float32 -> bfloat16:
    W_merged = W_base + (alpha_m / r_m) * (B_m @ A_m) + (alpha_s / r_s) * (B_s @ A_s)

Why:
  1. Peak RAM is ~1 shard (~5 GB) instead of 15-30 GB — safe on 11 GiB RAM machines.
  2. Avoids calling PeftModel.merge_and_unload() on bitsandbytes 4-bit/8-bit quantized layers,
     ensuring NF4/INT8 quantize the exact merged weights cleanly.
  3. Writes a standard HuggingFace safetensors directory with tokenizer & config preserved.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def load_lora_deltas(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("use_rslora", False):
        scale = float(cfg["lora_alpha"]) / (float(cfg["r"]) ** 0.5)
    else:
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    if cfg.get("alpha_pattern") or cfg.get("rank_pattern"):
        raise RuntimeError(f"Non-empty alpha_pattern/rank_pattern not supported in {adapter_dir}")
    st_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(st_path), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in tensors.items():
        # Strip PEFT prefix e.g. "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
        nk = k
        if nk.startswith("base_model.model."):
            nk = nk[len("base_model.model."):]
        # Llama-3ForCausalLM base shards store transformer weights under "model.layers.*",
        # whereas Llama-3EncoderModel LoRA keys use "layers.*".
        if nk.startswith("layers."):
            nk = "model." + nk
        if ".lora_A." in nk:
            base = nk.split(".lora_A.")[0] + ".weight"
            pairs.setdefault(base, {})["A"] = v
        elif ".lora_B." in nk:
            base = nk.split(".lora_B.")[0] + ".weight"
            pairs.setdefault(base, {})["B"] = v
        else:
            raise RuntimeError(f"Unexpected LoRA key: {k}")
    out = {}
    for base, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise RuntimeError(f"Incomplete LoRA pair for {base}")
        out[base] = (ab["A"], ab["B"], scale)
    return out, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--mntp_dir", required=True)
    ap.add_argument("--sup_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--orig_base_id", default="meta-llama/Meta-Llama-3-8B-Instruct")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_dir = Path(args.base_dir)
    mntp_dir = Path(args.mntp_dir)
    sup_dir = Path(args.sup_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Merge] Loading LoRA adapters...", flush=True)
    mntp_lora, mntp_cfg = load_lora_deltas(mntp_dir)
    sup_lora, sup_cfg = load_lora_deltas(sup_dir)
    print(f"  MNTP: {len(mntp_lora)} targets (r={mntp_cfg['r']}, alpha={mntp_cfg['lora_alpha']})", flush=True)
    print(f"  SUP : {len(sup_lora)} targets (r={sup_cfg['r']}, alpha={sup_cfg['lora_alpha']})", flush=True)

    # Copy metadata/tokenizer/index files from base_dir
    for p in base_dir.iterdir():
        if p.is_file() and not p.name.endswith((".safetensors", ".bin", ".pt")):
            shutil.copy2(p, out_dir / p.name)
    # Preserve _name_or_path in config.json so LLM2Vec.prepare_for_tokenization uses [INST] ... [/INST]
    cfg_p = out_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["_name_or_path"] = args.orig_base_id
    cfg["torch_dtype"] = "bfloat16"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy llm2vec_config.json if present in sup_dir
    for extra in ("llm2vec_config.json",):
        ep = sup_dir / extra
        if ep.exists():
            shutil.copy2(ep, out_dir / extra)

    shards = sorted(p for p in base_dir.glob("model-*.safetensors"))
    if not shards:
        shards = sorted(p for p in base_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No .safetensors shards found in {base_dir}")

    matched_mntp = set()
    matched_sup = set()
    for sp in shards:
        ts = time.perf_counter()
        state = load_file(str(sp), device="cpu")
        n_upd = 0
        for k in list(state.keys()):
            w = state[k]
            if k in mntp_lora or k in sup_lora:
                wf = w.float()
                if k in mntp_lora:
                    a, b, s = mntp_lora[k]
                    wf = wf + s * (b.float() @ a.float())
                    matched_mntp.add(k)
                if k in sup_lora:
                    a, b, s = sup_lora[k]
                    wf = wf + s * (b.float() @ a.float())
                    matched_sup.add(k)
                state[k] = wf.to(torch.bfloat16).contiguous()
                n_upd += 1
        out_p = out_dir / sp.name
        save_file(state, str(out_p), metadata={"format": "pt"})
        del state
        gc.collect()
        print(f"  merged {sp.name}: {n_upd} weights updated in {time.perf_counter() - ts:.1f}s", flush=True)

    missing_m = set(mntp_lora.keys()) - matched_mntp
    missing_s = set(sup_lora.keys()) - matched_sup
    if missing_m or missing_s:
        raise RuntimeError(
            f"Unmatched LoRA keys! mntp_missing={sorted(missing_m)[:5]} sup_missing={sorted(missing_s)[:5]}"
        )
    # Record merge manifest
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(
            {
                "orig_base_id": args.orig_base_id,
                "base_dir": str(base_dir),
                "mntp_dir": str(mntp_dir),
                "sup_dir": str(sup_dir),
                "mntp_matched": len(matched_mntp),
                "sup_matched": len(matched_sup),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Merge] Done -> {out_dir} (mntp={len(matched_mntp)}, sup={len(matched_sup)}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
