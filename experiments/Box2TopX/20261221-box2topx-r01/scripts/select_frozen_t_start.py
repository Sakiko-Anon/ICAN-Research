"""Select best t_start strictly from dev set (never peeks at held-out D3_test!) and freeze it."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261221-box2topx-r01")
dev_p = EXP / "metrics/stage4_dev.json"
dev = json.loads(dev_p.read_text())

cands = [
    ("T3_sparse", 0.0),
    ("T4_pchip_t025", 0.25),
    ("T4_pchip_t050", 0.50),
    ("T4_pchip_t075", 0.75),
]
print("=== D3_dev K3_9 t_start sweep (mean across N01-N06, seeds 42,43) ===")
scores = []
for mlabel, ts in cands:
    rows = [v for v in dev.values() if v.get("dataset") == "D3_dev" and v.get("condition") == "K3_9" and v.get("method") == mlabel]
    if not rows:
        continue
    fk = float(np.mean([r["nkf_fk_all_rel_bu"] for r in rows]))
    jk = float(np.mean([r["jerk_p95"] for r in rows]))
    rt = float(np.mean([r["nkf_rot_mean_deg"] for r in rows]))
    dfk = float(np.mean([r.get("direct_minus_fk_rms_bu", 0.0) for r in rows]))
    print(f"  {mlabel:16s} (t={ts:.2f}): nkf_fk={fk:.4f} rot={rt:.2f}° jerk95={jk:7.1f} dir-fk={dfk:.4f}")
    if ts > 0.0:
        scores.append((fk, jk, ts, mlabel))

scores.sort()
best_fk, best_jk, best_ts, best_ml = scores[0]
t_tag = f"t{int(round(best_ts * 100)):03d}"
out = {"t_start": best_ts, "t_tag": t_tag, "dev_method": best_ml, "dev_nkf_fk": round(best_fk, 4), "dev_jerk95": round(best_jk, 1)}
(EXP / "metrics/frozen_t_start.json").write_text(json.dumps(out, indent=2))
print(f"FROZEN from dev: t_start={best_ts} ({t_tag}) -> metrics/frozen_t_start.json")
