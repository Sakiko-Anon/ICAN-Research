import csv
import json
import sys
from pathlib import Path

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
tag10, tag20 = sys.argv[1:3]
jobs = [json.loads((RUN / 'jobs' / f'{tag}.json').read_text(encoding='utf-8')) for tag in (tag10, tag20)]
metrics = [json.loads((RUN / 'analysis' / tag / 'metrics.json').read_text(encoding='utf-8')) for tag in (tag10, tag20)]
assert jobs[0]['overlap'] == 10 and jobs[1]['overlap'] == 20
assert jobs[0]['case'] == jobs[1]['case'] and jobs[0]['seed'] == jobs[1]['seed']
assert jobs[0]['prompts'] == jobs[1]['prompts']
assert len(metrics[0]['seams']) == len(metrics[1]['seams'])
records = []
for index, (a, b) in enumerate(zip(metrics[0]['seams'], metrics[1]['seams'])):
    records.append({
        'seam_ordinal': index,
        'o10_first_new_frame': a['first_new_frame'], 'o20_first_new_frame': b['first_new_frame'],
        'o10_root_horizontal_speed_across_seam': a['root_horizontal_speed_across_seam'],
        'o20_root_horizontal_speed_across_seam': b['root_horizontal_speed_across_seam'],
        'o10_limb_max_speed_across_seam': a['limb_max_speed_across_seam'],
        'o20_limb_max_speed_across_seam': b['limb_max_speed_across_seam'],
        'o10_abs_yaw_step_across_seam_deg': abs(a['yaw_step_across_seam_deg']),
        'o20_abs_yaw_step_across_seam_deg': abs(b['yaw_step_across_seam_deg']),
        'o10_contact_slide_max_across_seam': a['contact_slide_max_across_seam'],
        'o20_contact_slide_max_across_seam': b['contact_slide_max_across_seam'],
        'o10_large_root_flag': a['large_instantaneous_root_displacement_flag'],
        'o20_large_root_flag': b['large_instantaneous_root_displacement_flag'],
        'o10_large_limb_flag': a['large_instantaneous_limb_displacement_flag'],
        'o20_large_limb_flag': b['large_instantaneous_limb_displacement_flag'],
    })
result = {
    'tags': [tag10, tag20], 'same_case_seed_prompts': True,
    'o10_frames_duration': [metrics[0]['frames'], metrics[0]['duration_seconds']],
    'o20_frames_duration': [metrics[1]['frames'], metrics[1]['duration_seconds']],
    'comparison_alignment': 'By seam ordinal and each seam-centered +/-5 frame neighborhood. Absolute timestamps differ because appended length changes from 50 to 40 frames.',
    'seams': records,
    'note': 'Same seed does not make whole trajectories identical after changed overlap; this is a targeted paired diagnostic, not a claim of isolated causal equivalence.',
}
out = RUN / 'analysis' / f'{tag10}_vs_{tag20}'
out.mkdir(parents=True, exist_ok=True)
(out / 'comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
with (out / 'comparison.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print(json.dumps(result, indent=2, ensure_ascii=False))
