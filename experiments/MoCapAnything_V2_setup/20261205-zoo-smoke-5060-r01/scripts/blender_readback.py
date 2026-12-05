"""Import one BVH in Blender background mode and record the animation curves."""
import json
import sys
from pathlib import Path

import bpy

source = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(
    filepath=str(source), target="ARMATURE", update_scene_fps=True,
)
rigs = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
assert len(rigs) == 1, f"Expected one armature, found {len(rigs)}"
rig = rigs[0]
action = rig.animation_data.action
curves = list(action.fcurves)
animated = sum(
    max(key.co.y for key in curve.keyframe_points) -
    min(key.co.y for key in curve.keyframe_points) > 1e-6
    for curve in curves if curve.keyframe_points
)
assert len(rig.data.bones) > 1 and animated > 0 and action.frame_range.y > action.frame_range.x
print("MOCAP_READBACK " + json.dumps({
    "bones": len(rig.data.bones),
    "action": action.name,
    "action_frame_range": list(action.frame_range),
    "curves": len(curves),
    "animated_curves": animated,
    "blender_fps": bpy.context.scene.render.fps / bpy.context.scene.render.fps_base,
}))
