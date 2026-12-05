#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "$0")/.." || exit 1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/intermediate/m6/tmp"
python=/home/felix/miniconda3/envs/unimate/bin/python
log=logs/m6_runner.log
mkdir -p "$TMPDIR" outputs/animated
record() {
    (
        flock -x 9 || exit 1
        printf "$@" >> "$log"
    ) 9>>intermediate/m6/runner.lock
}
run() {
    local name=$1 code command_line
    shift
    printf -v command_line '%q ' "$@"
    record '%s START %s command=%s\n' "$(date -Iseconds)" "$name" "$command_line"
    "$@" > "intermediate/m6/$name.log" 2>&1
    code=$?
    record '%s END %s exit=%s log=intermediate/m6/%s.log\n' "$(date -Iseconds)" "$name" "$code" "$name"
    return "$code"
}
case "$1" in
    verify)
        run "verify_$3" "$python" -B scripts/m6_animation.py verify "$2" "$3"
        ;;
    export)
        run "export_$3" "$python" -B scripts/m6_animation.py export "$2" "$3"
        ;;
    comparison)
        run comparison "$python" -B scripts/m6_comparison.py
        ;;
    environment)
        run blender_cli blender -b -noaudio -t 1 --factory-startup --python-exit-code 1 \
            --python-expr 'import bpy; print(bpy.app.version_string); print([(op.get_rna_type().identifier) for op in [bpy.ops.export_scene.gltf,bpy.ops.export_scene.fbx,bpy.ops.import_scene.gltf,bpy.ops.import_scene.fbx]])'
        run cli_loguru blender -b -noaudio -t 1 --factory-startup --python-exit-code 1 --python-expr 'import loguru'
        run conda_bpy "$python" -B -c 'import bpy,loguru,imageio_ffmpeg; print(bpy.app.version_string); print([(op.get_rna_type().identifier) for op in [bpy.ops.export_scene.gltf,bpy.ops.export_scene.fbx,bpy.ops.import_scene.gltf,bpy.ops.import_scene.fbx]]); print(imageio_ffmpeg.get_ffmpeg_exe())'
        ;;
    *) exit 2 ;;
esac
