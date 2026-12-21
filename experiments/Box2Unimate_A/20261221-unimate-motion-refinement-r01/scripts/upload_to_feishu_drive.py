#!/usr/bin/env python3
"""Transcode videos to H.264, pack large binary deliverables into standalone <=17 MB ZIPs,
and upload everything for 20261221-unimate-motion-refinement-r01 to Feishu Drive.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import time
import zipfile

ROOT = pathlib.Path(r"D:\Projects\SSH\ican")
EXP = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01"
STAGE = pathlib.Path(r"C:\Users\felix\.gemini\antigravity\brain\2c578977-5213-40ab-a0aa-9d71d8415b26\scratch\unimate_ref_drive_stage")
FOLDER_TOKEN = "QQbufdfkVlmERcdnvHtcw4uDnhc"
FOLDER_URL = f"https://gcntfe9jqoe9.feishu.cn/drive/folder/{FOLDER_TOKEN}"
CLI = r"D:\software\nodejs\node_global\node_modules\@larksuite\cli\bin\lark-cli.exe"
FFMPEG = r"C:\Users\felix\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe"
ENV = dict(os.environ, LARKSUITE_CLI_NO_UPDATE_NOTIFIER="1", LARKSUITE_CLI_NO_SKILLS_NOTIFIER="1")
MAX_ZIP_BYTES = 17_000_000  # safely under Feishu Drive's 20 MB single-file upload cap


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_cli(args, cwd=None, retries=4):
    for attempt in range(retries):
        r = subprocess.run(
            [CLI, "--profile", "research", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=ENV,
        )
        if r.returncode == 0:
            data = json.loads(r.stdout)
            if not data.get("ok", False):
                raise RuntimeError(f"lark-cli ok!=true: {r.stdout}")
            return data
        err_l = (r.stderr + r.stdout).lower()
        if attempt + 1 < retries and any(k in err_l for k in ("timeout", "rate", "connection", "eof", "502", "503", "429")):
            time.sleep(3 * (attempt + 1))
            continue
        raise RuntimeError(f"lark-cli failed (rc={r.returncode}): {' '.join(args)}\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")


def transcode_videos(out_dir: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    items = []
    vids = sorted((EXP / "comparisons/videos").glob("*.mp4"))
    for src in vids:
        if src.name == "summary_refinement_reel.mp4":
            continue
        dst = out_dir / src.name
        subprocess.run(
            [FFMPEG, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        print(f"[H264] {dst.name}: {dst.stat().st_size/1024:.1f} KB", flush=True)
        items.append((dst, dst.name, "comparison_video_h264"))

    picks = [out_dir / n for n in ("S03_left_arm_raise_K3_9_refinement.mp4", "N01_walk_G3_30_refinement.mp4", "N07_run_G4_45_refinement.mp4") if (out_dir / n).exists()]
    if picks:
        concat_txt = out_dir / "concat_summary.txt"
        concat_txt.write_text("\n".join(f"file '{p.name}'" for p in picks), encoding="utf-8")
        reel = out_dir / "summary_refinement_reel.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(reel)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        concat_txt.unlink(missing_ok=True)
        print(f"[H264] {reel.name}: {reel.stat().st_size/1024:.1f} KB", flush=True)
        items.append((reel, reel.name, "comparison_video_h264"))
    return items


def pack_standalone_zips(prefix: str, pairs: list[tuple[pathlib.Path, str]], out_dir: pathlib.Path) -> list[pathlib.Path]:
    out_zips = []
    part = 1
    zf = None
    cur_path = None
    for src, arcname in pairs:
        if zf is None:
            cur_path = out_dir / f"{prefix}_part{part:02d}.zip"
            zf = zipfile.ZipFile(cur_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6)
            out_zips.append(cur_path)
        zf.write(src, arcname)
        if cur_path.stat().st_size >= MAX_ZIP_BYTES - 2_000_000:
            zf.close()
            zf = None
            part += 1
    if zf is not None:
        zf.close()
    if len(out_zips) == 1:
        single = out_dir / f"{prefix}.zip"
        if single.exists():
            single.unlink()
        out_zips[0].rename(single)
        out_zips = [single]
    for zp in out_zips:
        sz = zp.stat().st_size
        assert sz < 19_500_000, f"ZIP too big: {zp.name} = {sz/1e6:.2f} MB"
        print(f"[ZIP] {zp.name}: {sz/1e6:.2f} MB", flush=True)
    return out_zips


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    upload_items: list[tuple[pathlib.Path, str, str]] = []

    # 1. H.264 comparison videos
    upload_items.extend(transcode_videos(STAGE))

    # 2. Blender animations (12 editable .blend/.glb/.fbx + export_check.json)
    anim_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "animations").rglob("*")) if p.is_file()]
    for zp in pack_standalone_zips("animations_blender_xbot52", anim_pairs, STAGE):
        upload_items.append((zp, zp.name, "animations_zip"))

    # 3. D3 natural motion inputs (N01..N12.npz)
    inp_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "inputs").rglob("*")) if p.is_file()]
    for zp in pack_standalone_zips("inputs_d3_natural_motions", inp_pairs, STAGE):
        upload_items.append((zp, zp.name, "inputs_zip"))

    # 4. Runs (keyframe_density, missing_motion, refinement raw + R5 outputs)
    run_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "runs").rglob("*")) if p.is_file()]
    for zp in pack_standalone_zips("runs_all768_npz", run_pairs, STAGE):
        upload_items.append((zp, zp.name, "runs_zip"))

    # 5. README_drive.txt
    readme_txt = STAGE / "README_drive.txt"
    lines = [
        "ICAN Experiment Binary Archive: 20261221-unimate-motion-refinement-r01",
        f"Feishu Drive Folder: {FOLDER_URL}",
        "",
        "Contents:",
        "- 6 H.264 30 FPS side-by-side comparison videos + summary_refinement_reel.mp4",
        "- animations_blender_xbot52*.zip: 12 editable Blender 4.0.2 (.blend/.glb/.fbx) X-Bot 52 assets (glb_roundtrip_max_err = 1e-6)",
        "- inputs_d3_natural_motions.zip: 12 independent DancingBox HumanML3D D3 natural clips resampled 20->30 FPS (N01..N12.npz)",
        "- runs_all768_npz*.zip: all GPU keyframe_density, missing_motion, and refinement (raw + R5) .npz outputs",
        "",
        "Every ZIP is standalone <= 17 MB (Feishu single-upload cap: 20 MB).",
        "Reports, scripts, plots, contact sheets, and metrics tables are versioned on GitHub under:",
        "  experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/",
        "",
        "Files:",
    ]
    for p, name, cat in upload_items:
        lines.append(f"  - {name} ({p.stat().st_size / 1e6:.2f} MB) [{cat}]")
    readme_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    upload_items.append((readme_txt, "README_drive.txt", "readme"))

    total_mb = sum(p.stat().st_size for p, _, _ in upload_items) / 1e6
    print(f"\n[Upload] {len(upload_items)} files, total {total_mb:.2f} MB -> {FOLDER_URL}\n", flush=True)

    progress_p = STAGE / "upload_progress.json"
    uploaded_map = json.loads(progress_p.read_text(encoding="utf-8")) if progress_p.exists() else {}

    uploaded_records = []
    for idx, (p, name, cat) in enumerate(upload_items, 1):
        digest = sha256(p)
        sz = p.stat().st_size
        if name in uploaded_map and uploaded_map[name].get("sha256") == digest:
            rec = uploaded_map[name]
            print(f"[{idx:02d}/{len(upload_items)}] SKIP (already uploaded): {name}", flush=True)
            uploaded_records.append(rec)
            continue
        res = run_cli(["drive", "+upload", "--as", "user", "--folder-token", FOLDER_TOKEN, "--file", name], cwd=STAGE)
        d = res.get("data", {})
        tok = d.get("file_token") or d.get("token") or ""
        url = d.get("url") or (f"https://gcntfe9jqoe9.feishu.cn/file/{tok}" if tok else "")
        rec = {
            "name": name,
            "category": cat,
            "size_bytes": sz,
            "sha256": digest,
            "token": tok,
            "url": url,
        }
        uploaded_map[name] = rec
        progress_p.write_text(json.dumps(uploaded_map, indent=2, ensure_ascii=False), encoding="utf-8")
        uploaded_records.append(rec)
        print(f"[{idx:02d}/{len(upload_items)}] OK {name} ({sz/1e6:.2f} MB) -> {tok}", flush=True)

    summary = {
        "folder_token": FOLDER_TOKEN,
        "folder_url": FOLDER_URL,
        "uploaded_at": "2026-12-21",
        "total_uploaded_files": len(uploaded_records),
        "total_uploaded_bytes": sum(r["size_bytes"] for r in uploaded_records),
        "files": uploaded_records,
    }
    (EXP / "metrics/feishu_drive_upload.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FEISHU DRIVE UPLOAD COMPLETE (unimate-refinement): {len(uploaded_records)} files, {summary['total_uploaded_bytes']/1e6:.2f} MB ===", flush=True)


if __name__ == "__main__":
    main()
