import json
from pathlib import Path

REF = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/metrics")
for name in ("exp1_cpu_baselines.json", "exp1_gpu_unimate.json", "exp2_cpu_baselines.json", "exp2_body_gpu.json", "exp2_limb_gpu.json", "exp3_dev.json", "exp3_test.json", "exp3_test_summary.json"):
    p = REF / name
    d = json.loads(p.read_text())
    if isinstance(d, list):
        print(f"=== {name}: list len={len(d)} ===")
        if d:
            print("  sample[0]:", d[0])
            ks = sorted({str(x.get("condition", x.get("task", x.get("setting", "")))) for x in d if isinstance(x, dict)})
            ms = sorted({str(x.get("method", "")) for x in d if isinstance(x, dict)})
            print("  conditions:", ks[:15])
            print("  methods:", ms[:15])
    else:
        print(f"=== {name}: dict keys={list(d.keys())[:10]} ===")
        for k in list(d.keys())[:2]:
            v = d[k]
            print(f"  {k}: {str(v)[:300]}")
