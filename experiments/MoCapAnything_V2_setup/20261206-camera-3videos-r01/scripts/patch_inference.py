#!/usr/bin/env python3
"""Create experiment-local patched copy of video2pose2rot.py.
- Raise MAX_SEQ_LEN to 512 (covers 411)
- Soften check_and_clean_output_dir to never rmtree outside its save_dir, and skip delete when MOCAP_SKIP_CLEAN=1
Keep Diff under patches/.
"""
from pathlib import Path
import shutil, difflib, os, re

repo = Path("/mnt/d/Projects/SSH/ican/MoCapAnything_V2")
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
src = repo / "inference" / "video2pose2rot.py"
dst_dir = exp / "patches" / "inference"
dst_dir.mkdir(parents=True, exist_ok=True)
bak = dst_dir / "video2pose2rot.py.upstream.bak"
dst = dst_dir / "video2pose2rot.py"
shutil.copy2(src, bak)
text = src.read_text(encoding="utf-8")
orig = text

# 1) MAX_SEQ_LEN
if "MAX_SEQ_LEN = 301" not in text:
    raise SystemExit("MAX_SEQ_LEN = 301 not found; abort")
text = text.replace("MAX_SEQ_LEN = 301", "MAX_SEQ_LEN = 512  # patched for 20261206-camera-3videos-r01 (was 301)")

# 2) wrap destructive clean
old = '''def check_and_clean_output_dir(save_dir, expected_frames):
    """
    Walk save_dir for all .mp4 files. If any has frame count != expected_frames,
    delete the ENTIRE save_dir (to avoid leftover mesh files causing GPU OOM)
    and return True. Otherwise return False.
    """
    if not os.path.isdir(save_dir):
        return False
'''

new = '''def check_and_clean_output_dir(save_dir, expected_frames):
    """
    Walk save_dir for all .mp4 files. If any has frame count != expected_frames,
    delete the ENTIRE save_dir (to avoid leftover mesh files causing GPU OOM)
    and return True. Otherwise return False.

    Patched for 20261206-camera-3videos-r01:
    - honor MOCAP_SKIP_CLEAN=1 to disable destructive deletes
    - refuse to delete if save_dir does not contain the experiment tag
    """
    if os.environ.get("MOCAP_SKIP_CLEAN", "1") == "1":
        logger.warning(f"[CHECK] MOCAP_SKIP_CLEAN=1; skip destructive clean for {save_dir}")
        return False
    if "20261206-camera-3videos-r01" not in os.path.abspath(save_dir):
        logger.warning(f"[CHECK] refuse clean outside experiment dir: {save_dir}")
        return False
    if not os.path.isdir(save_dir):
        return False
'''
if old not in text:
    raise SystemExit("check_and_clean_output_dir header not found exactly; abort")
text = text.replace(old, new, 1)

dst.write_text(text, encoding="utf-8")
diff = difflib.unified_diff(
    orig.splitlines(keepends=True),
    text.splitlines(keepends=True),
    fromfile="video2pose2rot.py.upstream",
    tofile="video2pose2rot.py.patched",
)
diff_path = exp / "patches" / "video2pose2rot.py.diff"
diff_path.write_text("".join(diff), encoding="utf-8")
print("wrote", dst)
print("diff", diff_path)
print("MAX_SEQ_LEN patched", "MAX_SEQ_LEN = 512" in text)
