import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
media = json.loads((RUN / 'media/manifest.json').read_text())
review = json.loads((RUN / 'visual_review.json').read_text())
tag = review['best']
assert tag == 'd_smooth'
assert skin[tag]['criteria']['numeric_identifiable_jump']
assert not skin[tag]['criteria']['adjacent_root_discontinuity_flag']
assert not skin[tag]['criteria']['adjacent_vertex_discontinuity_flag']
assert not skin[tag]['criteria']['skin_deformation_flag']
assert review['reviews'][tag]['visual_naturalness'] == 'pass_sparse_deterministic_baseline'
glb = Path(skin[tag]['glb'])
record = {
    'tag': tag,
    'method': 'Five-sparse-pose deterministic piecewise joint SLERP + smoothstep root translation; additional anchors and smoothing, not a UniMate sample.',
    'selection_rule': 'Numeric identifiable jump, no preregistered continuity/deformation flag, and acceptable visual transition review. Preferred over d_slerp for continuous zero phase velocity at segment joins, not for reference-error minimization.',
    'glb': str(glb),
    'project_relative_glb': str(glb.relative_to(PROJECT)),
    'glb_sha256': hashlib.sha256(glb.read_bytes()).hexdigest(),
    'mp4': str(RUN / 'media/best_reference.mp4'),
    'keyframes': str(RUN / 'media/best_reference_keyframes.jpg'),
    'mp4_sha256': media['outputs']['best_reference.mp4']['sha256'],
    'keyframes_sha256': media['outputs']['best_reference_keyframes.jpg']['sha256'],
    'unimate_best_natural_sample': None,
    'unimate_natural_sample_note': 'No A/B/D UniMate sample passed both numeric and visual naturalness review.',
}
(RUN / 'exports/best_case.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
print(json.dumps(record, indent=2))
