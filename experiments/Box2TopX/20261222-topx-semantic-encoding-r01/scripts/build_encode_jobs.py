#!/usr/bin/env python3
"""Build the complete encoding job JSONs (official demos, X-Bot 52, Sheep, Bird, and all prompts)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-r01"

# Official demo subset for numerical verification (includes humanoid + avian + quadruped!)
DEMO_CHECKS = [
    ("viking_worker", 1),
    ("viking_worker", 2),
    ("crawling_human", 1),
    ("stag", 1),
    ("bat", 1),
]

# X-Bot 52 native text prompts (exact task spec + phrasing/direction/speed controls)
XBOT_PROMPTS = [
    # Task spec base 6 ("A humanoid ...")
    ("xbot_idle_hum", "A humanoid stands still."),
    ("xbot_left_arm_raise_hum", "A humanoid raises its left arm sideways."),
    ("xbot_left_elbow_bend_hum", "A humanoid bends its left elbow."),
    ("xbot_left_arm_compound_hum", "A humanoid raises its left arm and bends its elbow."),
    ("xbot_right_leg_knee_hum", "A humanoid lifts its right leg and bends its knee."),
    ("xbot_dual_arms_opp_hum", "A humanoid raises one arm while lowering the other."),
    # Extra left/right swap & speed controls ("A humanoid ...")
    ("xbot_right_arm_raise_hum", "A humanoid raises its right arm sideways."),
    ("xbot_left_leg_knee_hum", "A humanoid lifts its left leg and bends its knee."),
    ("xbot_left_arm_fast_hum", "A humanoid raises its left arm sideways quickly."),
    ("xbot_left_arm_slow_hum", "A humanoid raises its left arm sideways slowly."),
    # Official training phrasing controls ("An object ...")
    ("xbot_idle_obj", "An object stands still."),
    ("xbot_left_arm_raise_obj", "An object raises its left arm sideways."),
    ("xbot_right_arm_raise_obj", "An object raises its right arm sideways."),
    ("xbot_left_elbow_bend_obj", "An object bends its left elbow."),
    ("xbot_left_arm_compound_obj", "An object raises its left arm and bends its elbow."),
    ("xbot_right_leg_knee_obj", "An object lifts its right leg and bends its knee."),
    ("xbot_dual_arms_opp_obj", "An object raises one arm while lowering the other."),
    ("xbot_left_arm_fast_obj", "An object raises its left arm sideways quickly."),
    ("xbot_left_arm_slow_obj", "An object raises its left arm sideways slowly."),
    # Box2TopX D3 held-out test clip prompts (action-only, ZERO hidden-frame leak!)
    ("d3_N07_run", "An object runs forward."),
    ("d3_N08_walk_turn", "An object walks forward and turns."),
    ("d3_N09_squat_hold", "An object squats down and holds."),
    ("d3_N10_jump_forward", "An object jumps forward."),
    ("d3_N11_wave_left", "An object waves its left hand."),
    ("d3_N12_punch_kick", "An object punches and kicks."),
]

# Non-humanoid prompts (Sheep & Bird)
NONHUM_PROMPTS = [
    ("sheep_walk", "An object walks forward."),
    ("sheep_jump", "An object jumps up."),
    ("sheep_lower_head", "An object lowers its head."),
    ("sheep_walk_sp", "A sheep walks forward."),
    ("bird_walk", "An object walks forward."),
    ("bird_jump", "An object jumps up."),
    ("bird_lower_head", "An object lowers its head."),
    ("bird_flap", "An object flaps its wings in place."),
]


def main():
    jobs_dir = EXP / "scripts/encode_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    # Job 1: Full encoding job (for nf4_gpu / int8_auto)
    captions = []
    rigs = []
    for demo, idx in DEMO_CHECKS:
        pj = json.loads((TOPX_REPO / "demo" / demo / "prompts.json").read_text())
        txt = pj["prompts"][idx - 1]["text"]
        captions.append({"key": f"demo_{demo}_{idx}", "text": txt, "save_name": f"demos/{demo}_text_emb_{idx}.npy"})
    for demo in sorted({d for d, _ in DEMO_CHECKS}):
        sk = np.load(TOPX_REPO / "demo" / demo / "skeleton.npz", allow_pickle=False)
        rigs.append({"key": f"demo_{demo}", "descriptions": [str(x) for x in sk["joint_descriptions"]], "save_name": f"demos/{demo}_joint_sem.npy"})

    for k, txt in XBOT_PROMPTS + NONHUM_PROMPTS:
        captions.append({"key": k, "text": txt, "save_name": f"captions/{k}.npy"})

    for label in ("xbot52", "sheep", "bird"):
        meta = json.loads((EXP / f"embeddings/rigs/{label}_descriptions.json").read_text())
        rigs.append({"key": label, "descriptions": [j["desc"] for j in meta["joints"]], "save_name": f"rigs/{label}_joint_sem.npy"})

    (jobs_dir / "full_job.json").write_text(json.dumps({"captions": captions, "rigs": rigs}, indent=2, ensure_ascii=False))

    # Job 2: Lightweight bf16 CPU reference sample (for quantization error verification!)
    ref_caps = [
        {"key": "demo_viking_worker_1", "text": json.loads((TOPX_REPO / "demo/viking_worker/prompts.json").read_text())["prompts"][0]["text"], "save_name": "demos/viking_worker_text_emb_1.npy"},
        {"key": "demo_crawling_human_1", "text": json.loads((TOPX_REPO / "demo/crawling_human/prompts.json").read_text())["prompts"][0]["text"], "save_name": "demos/crawling_human_text_emb_1.npy"},
        {"key": "xbot_left_arm_raise_obj", "text": "An object raises its left arm sideways.", "save_name": "captions/xbot_left_arm_raise_obj.npy"},
    ]
    vk_sk = np.load(TOPX_REPO / "demo/viking_worker/skeleton.npz", allow_pickle=False)
    ref_rigs = [
        {"key": "demo_viking_worker", "descriptions": [str(x) for x in vk_sk["joint_descriptions"]], "save_name": "demos/viking_worker_joint_sem.npy"},
    ]
    (jobs_dir / "bf16_ref_sample_job.json").write_text(json.dumps({"captions": ref_caps, "rigs": ref_rigs}, indent=2, ensure_ascii=False))
    print(f"Wrote full_job.json ({len(captions)} caps, {len(rigs)} rigs) & bf16_ref_sample_job.json ({len(ref_caps)} caps, {len(ref_rigs)} rigs)")


if __name__ == "__main__":
    main()
