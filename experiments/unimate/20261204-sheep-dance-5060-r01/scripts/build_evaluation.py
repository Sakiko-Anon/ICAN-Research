import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
RUN_WSL = "/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01"
metrics = {}
for group in ("primary", "simple_head_tap"):
    metrics.update(json.loads((OUT / f"metrics_{group}.json").read_text())["results"])
verification = json.loads((OUT / "verification_primary.json").read_text())

review = {
    "primary_side_step_42": {
        "recognition": "不可辨认为四拍左右侧步舞；主要是轻微站姿和重心变化，没有左右并步节奏。",
        "continuity": "连续，但动作幅度极小。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "比 seed 43 的后腿动作更弱；两者都没有目标侧步。",
        "recommendation": "不推荐。",
    },
    "primary_side_step_43": {
        "recognition": "不可辨认为左右侧步；主要可见后腿踢动或抬后腿。",
        "continuity": "动作连续，但后腿运动不符合目标。",
        "skeleton": "未见骨架崩坏；有轻微穿地，仅记录，不据此否决。",
        "comparison": "比 seed 42 动作大，但不是正确语义。",
        "recommendation": "不推荐。",
    },
    "primary_head_tap_42": {
        "recognition": "有轻微头部和前蹄运动，但无清晰左右摇头及交替点蹄节奏。",
        "continuity": "连续、动作偏弱。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "比 seed 43 更有动作迹象，因此选它做简化 prompt 的方向；简化组仍未成功。",
        "recommendation": "不推荐为完成动作，仅作对照。",
    },
    "primary_head_tap_43": {
        "recognition": "近乎站立，不能辨认摇头和交替点蹄。",
        "continuity": "连续但近似静止。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "比同 prompt seed 42 更弱；简化 seed 43 虽有更多运动，也不是交替点蹄。",
        "recommendation": "不推荐。",
    },
    "primary_two_hops_quarter_turn_42": {
        "recognition": "部分可辨认：27–39、49–59 帧为两段四蹄腾空，中间落地；第二次到结尾仍未落地，且没有第二次四分之一转身。",
        "continuity": "第一跳完整，第二跳在片段结束时仍未完成；不能按完整两跳落地验收。",
        "skeleton": "未见整体崩坏；局部边拉伸和极小穿地仅记录。",
        "comparison": "是本轮唯一出现两次清晰垂直腾空弧的片段；seed 43 同 prompt 近乎无跳跃。",
        "recommendation": "本轮首选的部分动作候选；不是完整通过，也不是跳舞。",
        "recommended": True,
    },
    "primary_two_hops_quarter_turn_43": {
        "recognition": "不可辨认为两次短跳或第二次90度转身，只有小幅姿态变化。",
        "continuity": "连续但动作很弱。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "明显弱于 seed 42 的两段腾空。",
        "recommendation": "不推荐。",
    },
    "primary_generic_dance_42": {
        "recognition": "不可辨认为舞蹈；更像低姿重心变化和腿部摆动。",
        "continuity": "连续，但体态不自然。",
        "skeleton": "有明显蒙皮拉伸和低姿变形，未达到自然舞蹈体态；穿地仅作附带记录。",
        "comparison": "与 seed 43 的行走式结果不同，但同样不能算跳舞。",
        "recommendation": "不推荐。",
    },
    "primary_generic_dance_43": {
        "recognition": "更像行走和整体平移，不能把根位移当作舞步。",
        "continuity": "有连续步态，但不是目标舞蹈，末段变化较快。",
        "skeleton": "未见骨架散架，但有明显蒙皮拉伸和体态失真。",
        "comparison": "根水平净位移0.4700，为各片段中很大；与原地跳舞要求相反。",
        "recommendation": "不推荐。",
    },
    "simple_head_tap_simple_head_tap_42": {
        "recognition": "近乎站立，无清晰摇头和交替抬前蹄。",
        "continuity": "连续但近似静止。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "简化 prompt 未相对原 head_tap seed 42 改善。",
        "recommendation": "不推荐。",
    },
    "simple_head_tap_simple_head_tap_43": {
        "recognition": "有转头和前蹄抬起，但两前蹄都在第34帧达到峰值，不是左右交替点蹄。",
        "continuity": "有较快姿态变化，整体仍连续。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "比简化 seed 42/44 动作多，但同步抬蹄不符合交替要求。",
        "recommendation": "不推荐为完成动作，仅作对照。",
    },
    "simple_head_tap_simple_head_tap_44": {
        "recognition": "近乎站立，无清晰摇头和交替抬前蹄。",
        "continuity": "连续但近似静止。",
        "skeleton": "未见骨架崩坏。",
        "comparison": "新增 seed 未带来改善；边拉伸最小也不等于动作成功。",
        "recommendation": "不推荐。",
    },
}
assert set(review) == set(metrics), (set(review) ^ set(metrics))
records = []
for tag in sorted(metrics):
    item = metrics[tag]
    seed = item["seed"]
    if item["group"] == "primary":
        command = f"bash {RUN_WSL}/scripts/sample_primary.sh {seed}"
    else:
        command = f"bash {RUN_WSL}/scripts/sample_text.sh simple_head_tap {seed} {RUN_WSL}/inputs/simple_head_tap.json"
    record = {
        "tag": tag,
        "prompt": item["prompt"],
        "seed": seed,
        "cfg_scale": item["cfg_scale"],
        "frames": item["frames"],
        "fps": item["fps"],
        "checkpoint": item["checkpoint"],
        "checkpoint_sha256": verification["checkpoint_sha256"],
        "cond": item["cond_path"],
        "canonical_glb": item["canonical_glb"],
        "command": command,
        "glb": item["glb"],
        "glb_sha256": item["glb_sha256"],
        "mp4": f"media/primary_simple_head_tap/{tag}.mp4",
        "keyframes": f"media/primary_simple_head_tap/{tag}_keyframes.jpg",
        "target_pass": False,
        "dance_pass": False,
        "recommended": review[tag].get("recommended", False),
        "max_ground_penetration_m": item["max_ground_penetration"],
        "worst_frame_p99_edge_stretch": item["worst_frame_p99_edge_stretch"],
        "max_edge_stretch": item["max_edge_stretch"],
        "root_xy_net_displacement_m": item["root_xy_net_displacement"],
        **review[tag],
    }
    records.append(record)
result = {
    "summary": {
        "generated_clips": len(records),
        "full_target_passes": 0,
        "dance_passes": 0,
        "recommended_partial_candidate": "primary_two_hops_quarter_turn_42",
        "motion_postprocessing": "none",
        "condition_input": "Static repaired SheepChain cond.npy and Sheep.glb only; no old jump animation",
    },
    "records": records,
}
path = OUT / "evaluation.json"
if path.exists():
    raise FileExistsError(path)
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print("WROTE", path, len(records))
