"""Forward-only SAM2.1 correction ablation on the pinned local Pi3 frames."""
import argparse
import inspect
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

HERE = Path(__file__).resolve().parents[1]
HISTORY = HERE.parent / "20261209-video01-arm-split-5090-r01"
BASE = HISTORY / "archive/B_v01/work_B/video_segments.npy"
FRAMES = HISTORY / "intermediate/pi3_shared/images_processed"
CHECKPOINT = HERE.parents[2] / "dancingbox/DancingBox/step1_bbox/sam2/checkpoints/sam2.1_hiera_large.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
IDS = [0, 1, 2, 3]


def load_base():
    return np.load(BASE, allow_pickle=True).item()


def add_clicks(predictor, state, frame, clicks):
    masks = None
    for obj, triples in clicks.items():
        xy_labels = np.asarray(triples)
        actual, ids, logits = predictor.add_new_points_or_box(
            inference_state=state, frame_idx=frame, obj_id=int(obj),
            points=xy_labels[:, :2].astype(np.float32),
            labels=xy_labels[:, 2].astype(np.int32),
        )
        assert actual == frame
        masks = {obj_id: (score > 0).cpu().numpy() for obj_id, score in zip(ids, logits, strict=True)}
    print(f"click frame={frame} object_ids={list(clicks)} areas={ {o: int(m.sum()) for o, m in masks.items()} }")
    return masks


def forward(predictor, state, first, last, result):
    indices = []
    for frame, ids, logits in predictor.propagate_in_video(
        state, start_frame_idx=first, max_frame_num_to_track=last-first
    ):
        assert ids == IDS
        indices.append(frame)
        result[frame] = {obj: (score > 0).cpu().numpy() for obj, score in zip(ids, logits, strict=True)}
    assert indices == list(range(first, last+1)), indices


def check_anchor(state, frame, clicks, preview, output):
    for obj in map(int, clicks):
        index = state["obj_id_to_idx"][obj]
        memory = state["output_dict_per_obj"][index]
        assert frame in memory["cond_frame_outputs"]
        assert frame not in memory["non_cond_frame_outputs"]
        i, j = preview[obj], output[frame][obj]
        print(f"anchor committed frame={frame} id={obj} preview_area={i.sum()} propagated_area={j.sum()} xor={np.count_nonzero(i ^ j)}")
        assert np.array_equal(i, j)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("B_v03a", "B_v03b", "B_v03c"))
    parser.add_argument("output", type=Path, help="New directory for this attempt")
    parser.add_argument("--smoke", action="store_true", help="Run three frames from the recovery anchor using the reset branch")
    args = parser.parse_args()
    config = json.loads((HERE / f"config/clicks_{args.version}.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from sam2 import __file__ as sam2_path
    print(f"torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name()} sam2={sam2_path}")
    for method in ("init_state", "add_new_points_or_box", "propagate_in_video", "reset_state"):
        print(f"{method}{inspect.signature(getattr(SAM2VideoPredictor, method))}")
    print(f"config={MODEL_CONFIG} checkpoint={CHECKPOINT} input={FRAMES} seed={seed}")
    assert sorted(path.name for path in FRAMES.glob("*.jpg")) == [f"{frame:05}.jpg" for frame in range(68)]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = build_sam2_video_predictor(
            MODEL_CONFIG, str(CHECKPOINT), device="cuda",
            hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
        )
        assert predictor.add_all_frames_to_correct_as_cond
        assert not predictor.non_overlap_masks and not predictor.non_overlap_masks_for_mem_enc
        assert not predictor.clear_non_cond_mem_around_input
        state = predictor.init_state(video_path=str(FRAMES))
        assert state["num_frames"] == 68
        m0, recovery, *middle = config["anchors"]
        anchor = recovery["mocap"]
        result = {}
        reset = config["strategy"] == "fresh_state"
        if not args.smoke:
            if reset:
                baseline = load_base()
                result.update({frame: baseline[frame] for frame in range(anchor)})
                print(f"frames 0..{anchor-1} copied byte-equivalent as arrays from B_v01, fresh state starts at {anchor}")
                assert not state["obj_ids"]
            else:
                add_clicks(predictor, state, 0, m0["clicks"])
                forward(predictor, state, 0, anchor, result)
                control = result.pop(anchor)
                np.savez_compressed(args.output / "anchor_before.npz", **{str(o): m for o, m in control.items()})
                for obj in IDS:
                    idx = state["obj_id_to_idx"][obj]
                    assert anchor in state["frames_tracked_per_obj"][idx]
        preview = add_clicks(predictor, state, anchor, recovery["clicks"])
        end = anchor+2 if args.smoke else 67
        first_end = middle[0]["mocap"] if middle and not args.smoke else end
        forward(predictor, state, anchor, first_end, result)
        check_anchor(state, anchor, recovery["clicks"], preview, result)
        if middle and not args.smoke:
            m1, = middle
            mid = m1["mocap"]
            preview = add_clicks(predictor, state, mid, m1["clicks"])
            forward(predictor, state, mid, end, result)
            check_anchor(state, mid, m1["clicks"], preview, result)
    expected = range(anchor if args.smoke else 0, end+1)
    assert sorted(result) == list(expected)
    np.savez_compressed(
        args.output / "threshold_masks.npz", mocap=np.array(list(expected)), ids=np.array(IDS),
        masks=np.stack([[result[f][o][0] for o in IDS] for f in expected]),
    )
    stats = {"version": args.version, "smoke": args.smoke, "frames": list(expected),
             "elapsed_seconds": round(time.monotonic()-start, 3),
             "peak_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20, 2),
             "peak_reserved_mib": round(torch.cuda.max_memory_reserved()/2**20, 2)}
    (args.output / "timings.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()