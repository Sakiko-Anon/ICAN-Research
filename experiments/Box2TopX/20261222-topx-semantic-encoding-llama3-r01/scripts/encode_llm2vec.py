#!/usr/bin/env python3
"""Reusable TopX-faithful LLM2Vec encoder supporting both Llama-3-8B and Llama-3-8B backbones.

Matches TopX `scripts/generate.py:431-470` and `src/data/text_encoders.py:12-120`:
  - Llama-3 backbone (official TopX):
      base = meta-llama/Meta-Llama-3-8B-Instruct
      mntp = McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp
      sup  = McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised
      wrap = <|start_header_id|>user<|end_header_id|>\\n\\n{text}<|eot_id|>
  - Llama-3-8B backbone (substitution while Llama-3 gated access is pending):
      base = mistralai/Llama-3-8B-Instruct-v0.2
      mntp = McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp
      sup  = McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised
      wrap = [INST] {text} [/INST]
  - Document path: prepare_for_tokenization(_convert_to_str("", text))
  - Strictly bs=1 (llm2vec pads on left; batching leaks position IDs!)
  - Captions: tokenizer max_length=128 (store cap 113), mean of embed_mask sentence-span token states
  - Joint descriptions: tokenizer max_length=64, enc.l2v.forward(...) default mean pooling

Modes:
  - nf4_gpu:   4-bit NF4 bitsandbytes on CUDA (~5 GB VRAM; fast on RTX 5060 8GB)
  - int8_auto: 8-bit bitsandbytes with GPU+CPU offload
  - bf16_cpu:  Full bf16 on CPU (+ swap; non-quantized reference!)
  - bf16_auto: Full bf16 with device_map="auto" GPU+CPU offload

Writes JSON metadata with wall time, peak RSS (MB), peak CUDA VRAM (MB), and exact parameters.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
sys.path.insert(0, str(TOPX_REPO))

CAPTION_MAX_LENGTH = 128
CAPTION_STORE_MAX_TOKENS = 113
DESC_MAX_LENGTH = 64

BACKBONES = {
    "llama3": {
        "base_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "mntp_id": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        "sup_id": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    },
    "mistral": {
        "base_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "mntp_id": "McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp",
        "sup_id": "McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised",
    },
}


def load_l2v(
    backbone: str,
    mode: str,
    merged_dir: str | None = None,
    mntp_dir: str | None = None,
    sup_dir: str | None = None,
):
    from transformers import BitsAndBytesConfig
    from llm2vec import LLM2Vec

    spec = BACKBONES[backbone]
    if merged_dir:
        base_arg = merged_dir
        peft_arg = None
    else:
        base_arg = mntp_dir or spec["mntp_id"]
        peft_arg = sup_dir or spec["sup_id"]

    kwargs = {
        "peft_model_name_or_path": peft_arg,
        "pooling_mode": "mean",
        "max_length": DESC_MAX_LENGTH,
        "enable_bidirectional": True,
    }
    if mode == "nf4_gpu":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["quantization_config"] = bnb
        kwargs["device_map"] = {"": 0}
        kwargs["torch_dtype"] = torch.bfloat16
    elif mode == "int8_auto":
        bnb = BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True)
        kwargs["quantization_config"] = bnb
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: "5000MiB", "cpu": "10GiB"}
        kwargs["torch_dtype"] = torch.bfloat16
    elif mode == "bf16_cpu":
        kwargs["device_map"] = "cpu"
        kwargs["torch_dtype"] = torch.bfloat16
    elif mode == "bf16_auto":
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: "5000MiB", "cpu": "14GiB"}
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unknown mode: {mode}")

    t0 = time.perf_counter()
    if mode in ("nf4_gpu", "int8_auto"):
        # Work around accelerate>=1.15 calling model.to(0) on single-GPU bitsandbytes models in transformers 4.44
        import transformers.modeling_utils as _mu
        _orig_dispatch = _mu.dispatch_model
        def _safe_dispatch(m, device_map, **dk):
            is_bnb = (
                getattr(m, "is_loaded_in_4bit", False)
                or getattr(m, "is_loaded_in_8bit", False)
                or any(type(p).__name__ in ("Params4bit", "Int8Params") for p in m.parameters())
            )
            if is_bnb and len(set(device_map.values())) == 1:
                tgt = list(device_map.values())[0]
                dev = f"cuda:{tgt}" if isinstance(tgt, int) else str(tgt)
                # Ensure non-parameter buffers (e.g. rotary_emb.inv_freq) are placed on the same device
                for mod in m.modules():
                    for bname, buf in list(mod._buffers.items()):
                        if buf is not None and str(buf.device) != dev:
                            mod._buffers[bname] = buf.to(dev)
                    # Also move any non-quantized float/bf16 params (e.g. layernorm, embed_tokens) left on cpu
                    for pname, p in list(mod._parameters.items()):
                        if p is not None and type(p).__name__ not in ("Params4bit", "Int8Params") and str(p.device) != dev:
                            mod._parameters[pname] = torch.nn.Parameter(p.data.to(dev), requires_grad=False)
                m.hf_device_map = dict(device_map)
                return m
            return _orig_dispatch(m, device_map, **dk)
        _mu.dispatch_model = _safe_dispatch
        try:
            l2v = LLM2Vec.from_pretrained(base_arg, **kwargs)
        finally:
            _mu.dispatch_model = _orig_dispatch
    else:
        l2v = LLM2Vec.from_pretrained(base_arg, **kwargs)
    # CRITICAL: Force canonical _name_or_path so prepare_for_tokenization() ALWAYS applies the right chat wrapper
    # (e.g. "[INST] ... [/INST]" for Llama-3, "<|start_header_id|>...<|eot_id|>" for Llama-3) even for local dirs!
    l2v.model.config._name_or_path = spec["base_id"]
    load_s = time.perf_counter() - t0
    return l2v, load_s, base_arg, peft_arg


@torch.no_grad()
def encode_descriptions(l2v, descriptions: list[str]) -> tuple[np.ndarray, float]:
    from llm2vec.llm2vec import batch_to_device

    l2v.max_length = DESC_MAX_LENGTH
    dev = next(l2v.model.parameters()).device
    uniq = sorted(set(descriptions))
    dim = int(l2v.model.config.hidden_size)
    E = np.zeros((len(uniq), dim), dtype=np.float32)
    t0 = time.perf_counter()
    for i, s in enumerate(uniq):
        wrapped = l2v.prepare_for_tokenization(l2v._convert_to_str("", s))
        feat = l2v.tokenize([wrapped])
        out = l2v.forward(batch_to_device(feat, dev))
        E[i] = out.float().cpu().numpy()[0]
    dt = time.perf_counter() - t0
    if not np.isfinite(E).all():
        raise RuntimeError("Non-finite joint-description embedding!")
    row = {s: i for i, s in enumerate(uniq)}
    return np.stack([E[row[d]] for d in descriptions]).astype(np.float32), dt


@torch.no_grad()
def encode_captions(l2v, captions: list[str], backbone: str) -> tuple[dict[str, np.ndarray], float, list[dict]]:
    """Exact TopX caption embedding: mean of embed_mask sentence-span token states."""
    from llm2vec.llm2vec import batch_to_device

    l2v.max_length = CAPTION_MAX_LENGTH
    tok = l2v.tokenizer
    dev = next(l2v.model.parameters()).device
    out_map = {}
    audit = []
    t0 = time.perf_counter()
    for idx, raw in enumerate(captions):
        cap = " ".join(raw.split())
        wrapped = l2v.prepare_for_tokenization(l2v._convert_to_str("", cap))
        feat = batch_to_device(l2v.tokenize([wrapped]), dev)
        embed_mask = feat.pop("embed_mask")
        n_tok = int((embed_mask.bool() & feat["attention_mask"].bool()).sum().item())
        if n_tok > CAPTION_STORE_MAX_TOKENS:
            raise RuntimeError(f"Caption spans {n_tok} > {CAPTION_STORE_MAX_TOKENS}: {cap!r}")
        h = l2v.model(**feat, use_cache=False).last_hidden_state.float().cpu()
        emb_b = embed_mask.bool().cpu()
        att_b = feat["attention_mask"].bool().cpu()
        if bool((emb_b & ~att_b).any()):
            raise RuntimeError(f"embed_mask marks padded positions for {cap!r}")
        # Verify contiguous mask & token alignment contract per backbone
        nz = emb_b[0].nonzero().flatten()
        if len(nz) and (int(nz[-1]) - int(nz[0]) + 1) != len(nz):
            raise RuntimeError(f"Non-contiguous embed_mask for {cap!r}")
        got_ids = feat["input_ids"].cpu()[0][emb_b[0]].tolist()
        if backbone == "llama3":
            doc_ids = tok(cap, add_special_tokens=False, return_tensors=None)["input_ids"]
            eot = tok.convert_tokens_to_ids("<|eot_id|>")
            expect = doc_ids + [eot]
            if got_ids != expect[:len(got_ids)]:
                raise RuntimeError(f"Llama-3 token span misaligned for {cap!r}")
        else:
            # Llama-3 wrapper: "[INST] " + "!@#$%^&*()" + cap + " [/INST]"
            expect_suffix = cap + " [/INST]"
            expect_ids = tok(expect_suffix, add_special_tokens=False, return_tensors=None)["input_ids"]
            if got_ids != expect_ids[:len(got_ids)]:
                # Check decoded text match if SentencePiece boundary merges space
                dec_got = tok.decode(got_ids, skip_special_tokens=False)
                if cap not in dec_got or "[/INST]" not in dec_got:
                    raise RuntimeError(f"Llama-3 token span misaligned for {cap!r}: got={dec_got!r}")
        if idx == 0:
            audit.append({
                "sample_cap": cap,
                "wrapped": wrapped,
                "n_total_tokens": int(feat["input_ids"].shape[1]),
                "n_embed_tokens": n_tok,
                "decoded_embed_span": tok.decode(got_ids, skip_special_tokens=False),
            })
        vec = h[0][emb_b[0]].mean(0).numpy().astype(np.float32)
        if not np.isfinite(vec).all():
            raise RuntimeError(f"Non-finite caption embedding for {cap!r}")
        out_map[cap] = vec
    dt = time.perf_counter() - t0
    return out_map, dt, audit


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["mistral", "llama3"], default="llama3")
    ap.add_argument("--mode", choices=["nf4_gpu", "int8_auto", "bf16_cpu", "bf16_auto"], required=True)
    ap.add_argument("--merged_dir", default=None, help="Pre-merged base+MNTP+SUP safetensors directory (recommended for quantized modes)")
    ap.add_argument("--mntp_dir", default=None)
    ap.add_argument("--sup_dir", default=None)
    ap.add_argument("--job", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    spec = BACKBONES[args.backbone]
    print(f"[LLM2Vec] Loading backbone={args.backbone} mode={args.mode} merged_dir={args.merged_dir} ...", flush=True)
    l2v, load_s, base_arg, peft_arg = load_l2v(
        args.backbone, args.mode, args.merged_dir, args.mntp_dir, args.sup_dir
    )
    vram_load = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    print(f"[LLM2Vec] Loaded in {load_s:.2f}s | peak_vram={vram_load} MB | peak_rss={peak_rss_mb()} MB | _name_or_path={l2v.model.config._name_or_path}", flush=True)

    meta = {
        "backbone": args.backbone,
        "base_id": spec["base_id"],
        "mntp_id": spec["mntp_id"],
        "supervised_id": spec["sup_id"],
        "loaded_base_arg": str(base_arg),
        "loaded_peft_arg": str(peft_arg) if peft_arg else None,
        "mode": args.mode,
        "load_s": round(load_s, 2),
        "load_peak_vram_mb": vram_load,
        "captions": [],
        "rigs": [],
    }

    cap_jobs = job.get("captions", [])
    if cap_jobs:
        texts = [c["text"] for c in cap_jobs]
        vecs, enc_s, audit = encode_captions(l2v, texts, args.backbone)
        meta["token_span_audit"] = audit
        for c in cap_jobs:
            cap_norm = " ".join(c["text"].split())
            save_p = out_dir / c["save_name"]
            save_p.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_p, vecs[cap_norm])
            meta["captions"].append({"key": c["key"], "text": cap_norm, "save_name": c["save_name"], "norm": round(float(np.linalg.norm(vecs[cap_norm])), 4)})
        meta["captions_encode_s"] = round(enc_s, 2)
        print(f"[LLM2Vec] Encoded {len(cap_jobs)} captions in {enc_s:.2f}s", flush=True)

    for rj in job.get("rigs", []):
        descs = rj["descriptions"]
        sem, enc_s = encode_descriptions(l2v, descs)
        save_p = out_dir / rj["save_name"]
        save_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_p, sem)
        meta["rigs"].append({
            "key": rj["key"],
            "n_joints": len(descs),
            "n_unique": len(set(descs)),
            "save_name": rj["save_name"],
            "encode_s": round(enc_s, 2),
            "mean_norm": round(float(np.linalg.norm(sem, axis=1).mean()), 4),
        })
        print(f"[LLM2Vec] Encoded rig {rj['key']} (J={len(descs)}, uniq={len(set(descs))}) in {enc_s:.2f}s", flush=True)

    meta["final_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    meta["final_peak_rss_mb"] = peak_rss_mb()
    meta_p = out_dir / f"encode_meta_{args.backbone}_{args.mode}.json"
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LLM2Vec] Done -> {meta_p} | peak_vram={meta['final_peak_vram_mb']} MB | peak_rss={meta['final_peak_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
