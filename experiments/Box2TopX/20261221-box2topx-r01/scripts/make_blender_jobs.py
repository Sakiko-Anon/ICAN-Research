import json
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261221-box2topx-r01")
jobs = [
    {"npz": str(EXP / "runs/T1_native_xbot52/viking_crouch_fall_s42.npz"), "out_dir": str(EXP / "animations/T1_native_viking_crouch_fall_s42")},
    {"npz": str(EXP / "runs/T1_native_xbot52/crawling_swim_s42.npz"), "out_dir": str(EXP / "animations/T1_native_crawling_swim_s42")},
    {"npz": str(EXP / "runs/stage4_60f/smoke/S03_left_arm_raise_K3_9_T4_pchip_t075_s42.npz"), "out_dir": str(EXP / "animations/S03_K3_9_T4_pchip_t075_s42")},
    {"npz": str(EXP / "runs/stage4_60f/test/N07_run_G4_45_T4_pchip_t075_s42.npz"), "out_dir": str(EXP / "animations/N07_run_G4_45_T4_pchip_t075_s42")},
    {"npz": str(EXP / "runs/stage4_60f/test/N07_run_G4_45_T4_pchip_t075_s42_R5.npz"), "out_dir": str(EXP / "animations/N07_run_G4_45_T4_pchip_t075_R5_s42")},
    {"npz": str(EXP / "runs/stage4_60f/test/N12_punch_kick_G3_30_T4_pchip_t075_s42.npz"), "out_dir": str(EXP / "animations/N12_punch_kick_G3_30_T4_pchip_t075_s42")},
    {"npz": str(EXP / "runs/stage5_longseq/standing-arm-elbow_T2_topx_dense_s42.npz"), "out_dir": str(EXP / "animations/standing-arm-elbow_full212_T2_dense_s42")},
    {"npz": str(EXP / "runs/stage5_longseq/standing-arm-elbow_T4_topx_pchip_t075_s42.npz"), "out_dir": str(EXP / "animations/standing-arm-elbow_full212_T4_pchip_t075_s42")},
    {"npz": str(EXP / "runs/stage5_longseq/tpose-arms_T4_topx_pchip_t075_s42.npz"), "out_dir": str(EXP / "animations/tpose-arms_full221_T4_pchip_t075_s42")},
    {"npz": str(EXP / "runs/stage5_longseq/standing-lifting_arm_T3_topx_sparse_s42.npz"), "out_dir": str(EXP / "animations/standing-lifting_arm_full129_T3_sparse_s42")},
]
jobs = [j for j in jobs if Path(j["npz"]).exists()]
out_p = EXP / "scripts/blender_jobs.json"
out_p.write_text(json.dumps(jobs, indent=2))
print(f"Wrote {len(jobs)} Blender jobs -> {out_p}")
