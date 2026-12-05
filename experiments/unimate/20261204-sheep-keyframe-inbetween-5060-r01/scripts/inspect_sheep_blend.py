import json
from pathlib import Path
import bpy

run = Path(__file__).resolve().parents[1]
blend = Path('/mnt/d/Projects/SSH/ican/provided_models/Farm Animal Pack/Blends/Sheep.blend')
bpy.ops.wm.open_mainfile(filepath=str(blend))
rows = []
for action in bpy.data.actions:
    rows.append({
        'name': action.name,
        'frame_range': list(action.frame_range),
        'users': action.users,
        'fcurves': len(action.fcurves),
    })
result = {
    'blend': str(blend),
    'actions': sorted(rows, key=lambda row: row['name']),
    'objects': [{'name': obj.name, 'type': obj.type} for obj in bpy.data.objects],
}
(run / 'logs').mkdir(parents=True, exist_ok=True)
(run / 'logs/sheep_blend_actions.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
