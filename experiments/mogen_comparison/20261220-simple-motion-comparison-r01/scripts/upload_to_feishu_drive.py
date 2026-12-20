#!/usr/bin/env python3
"""Package binary deliverables for 20261220-simple-motion-comparison-r01 and upload to Feishu Drive.

Creates a folder `20261220-simple-motion-comparison-r01` inside ICAN's Drive root folder
`CyfZfN87xlJ8rXdS7oBcwJoYnUf`, uploads preview MP4s directly for in-browser playback,
and uploads per-video animation ZIPs + compact MoCap/intermediate ZIPs.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import zipfile

ROOT = pathlib.Path(r"D:\Projects\SSH\ican")
EXP = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01"
STAGE = pathlib.Path(r"C:\Users\felix\.gemini\antigravity\brain\2c578977-5213-40ab-a0aa-9d71d8415b26\scratch\drive_stage")
PARENT_FOLDER = "CyfZfN87xlJ8rXdS7oBcwJoYnUf"
FOLDER_NAME = "20261220-simple-motion-comparison-r01"
CLI = r"D:\software\nodejs\node_global\node_modules\@larksuite\cli\bin\lark-cli.exe"
ENV = dict(os.environ, LARKSUITE_CLI_NO_UPDATE_NOTIFIER="1", LARKSUITE_CLI_NO_SKILLS_NOTIFIER="1")
VIDEOS = [
    "standing-idle",
    "standing-lifting_arm",
    "standing-bending_elbow",
    "standing-arm-elbow",
    "standing-leg-knee",
    "tpose-arms",
]


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_cli(args, cwd=None):
    r = subprocess.run(
        [CLI, "--profile", "research", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=ENV,
    )
    if r.returncode != 0:
        raise RuntimeError(f"lark-cli failed (rc={r.returncode}): {' '.join(args)}\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")
    return json.loads(r.stdout)


def make_zip(out_zip: pathlib.Path, files: list[tuple[pathlib.Path, str]]):
    if out_zip.exists():
        print(f"[ZIP] Reuse existing {out_zip.name} ({out_zip.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    t0 = time.monotonic()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in files:
            zf.write(src, arcname)
    print(f"[ZIP] Built {out_zip.name}: {len(files)} files, {out_zip.stat().st_size/1e6:.1f} MB in {time.monotonic()-t0:.1f}s", flush=True)


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    # 1. Build per-video animations ZIPs
    upload_items = []  # (path_in_stage_or_abs, filename, category)

    # Preview MP4s uploaded directly (copy/link into stage so --file is relative!)
    import shutil
    mp4_list = [EXP / "comparisons/summary_overview.mp4"] + [
        EXP / f"comparisons/videos/{v}_comparison.mp4" for v in VIDEOS
    ]
    for mp in mp4_list:
        dst = STAGE / mp.name
        if not dst.exists():
            shutil.copy2(mp, dst)
        upload_items.append((dst, mp.name, "comparison_video"))

    # Per-video animations ZIP (all .blend, .glb, .fbx, .npz, .json)
    for v in VIDEOS:
        vdir = EXP / "animations" / v
        pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted(vdir.rglob("*")) if p.is_file()]
        zp = STAGE / f"animations_{v}.zip"
        make_zip(zp, pairs)
        upload_items.append((zp, zp.name, "animations_zip"))

    # Compact MoCap ZIP (bboxes, masks, tracks, camera poses, MAV2 bvh/npy/mp4; exclude raw per-frame .obj & point_maps/*.npy)
    mocap_pairs = []
    for v in VIDEOS:
        mdir = EXP / "mocap" / v
        for p in sorted(mdir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(EXP).as_posix()
            if "/camera/mesh/" in rel or "/pi3_work/point_maps/" in rel or "/pi3_work/images_processed/" in rel:
                continue
            mocap_pairs.append((p, rel))
    mzp = STAGE / "mocap_compact.zip"
    make_zip(mzp, mocap_pairs)
    upload_items.append((mzp, mzp.name, "mocap_compact_zip"))

    # Intermediate features ZIP (UniMate features, DancingBox 20Hz hints & HumanML263 results, xbot_lbs_cache.npz)
    inter_pairs = []
    for p in sorted((EXP / "intermediate").rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(EXP).as_posix()
        if rel.startswith("intermediate/mav2/"):
            continue  # exact duplicates of Input_Videos/Simple_Test/*.mp4
        inter_pairs.append((p, rel))
    izp = STAGE / "intermediate_features.zip"
    make_zip(izp, inter_pairs)
    upload_items.append((izp, izp.name, "intermediate_features_zip"))

    # README note inside Drive folder
    readme_p = STAGE / "README_drive.txt"
    readme_p.write_text(
        "20261220-simple-motion-comparison-r01 大体积二进制产物档案\n"
        "GitHub 报告: https://github.com/Sakiko-Anon/ICAN-Research/blob/caa6850/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/REPORT_zh.md\n\n"
        "本目录包含：\n"
        "- summary_overview.mp4 及 6 段 *_comparison.mp4（可直接在飞书在线播放）\n"
        "- animations_<video>.zip × 6：全部 7 种方法在统一 52 关节 X-Bot 上的 .blend / .glb / .fbx / .npz 及回读校验 JSON\n"
        "- mocap_compact.zip：6 段视频的 3D 分段包围盒/轴向量、SAM2 掩膜、CoTracker3 轨迹、Pi3 相机位姿，以及 MoCapAnything V2 输出的 52 骨 BVH/NPY/预览 MP4\n"
        "- intermediate_features.zip：UniMate 52 关节特征、DancingBox 20Hz hint 与 HumanML263 生成结果、X-Bot LBS 网格缓存\n\n"
        "未上传的可再生/重复大文件（仍保留于本机 D:\\Projects\\SSH\\ican\\experiments\\mogen_comparison\\20261220-simple-motion-comparison-r01）：\n"
        "- mocap/*/mav2_raw/.../camera/mesh/*.obj（1,030 帧原始网格，3.57 GB）\n"
        "- mocap/*/pi3_work/point_maps/*.npy（170 帧原始点云，691 MB）\n"
        "- intermediate/mav2/videos_*/*.mp4（原视频副本，75 MB）\n",
        encoding="utf-8",
    )
    upload_items.append((readme_p, readme_p.name, "readme"))

    total_mb = sum(p.stat().st_size for p, _, _ in upload_items) / 1e6
    print(f"[Plan] {len(upload_items)} files, total upload size = {total_mb:.1f} MB", flush=True)

    # 2. Check if folder already exists inside PARENT_FOLDER; create if not
    lst = run_cli(["drive", "files", "list", "--as", "user", "--params",
                   json.dumps({"folder_token": PARENT_FOLDER, "page_size": 200}), "--format", "json"])
    existing = next((f for f in lst.get("data", {}).get("files", [])
                     if f.get("type") == "folder" and f.get("name") == FOLDER_NAME), None)
    if existing:
        folder_token = existing["token"]
        folder_url = existing.get("url") or f"https://gcntfe9jqoe9.feishu.cn/drive/folder/{folder_token}"
        print(f"[Folder] Reuse existing: {folder_url}", flush=True)
    else:
        cr = run_cli(["drive", "+create-folder", "--as", "user",
                      "--folder-token", PARENT_FOLDER, "--name", FOLDER_NAME, "--format", "json"])
        data = cr.get("data", cr)
        folder_token = data["folder_token"]
        folder_url = data.get("url") or f"https://gcntfe9jqoe9.feishu.cn/drive/folder/{folder_token}"
        print(f"[Folder] Created: {folder_url}", flush=True)

    # Check existing files in target folder to make script idempotent
    flst = run_cli(["drive", "files", "list", "--as", "user", "--params",
                    json.dumps({"folder_token": folder_token, "page_size": 200}), "--format", "json"])
    existing_files = {f["name"]: f for f in flst.get("data", {}).get("files", [])}

    # 3. Upload each file serially
    uploaded_records = []
    for path, fname, cat in upload_items:
        sz = path.stat().st_size
        digest = sha256(path)
        if fname in existing_files:
            ef = existing_files[fname]
            print(f"[Skip existing] {fname} token={ef['token']}", flush=True)
            uploaded_records.append({
                "name": fname, "category": cat, "size_bytes": sz, "sha256": digest,
                "token": ef["token"], "url": ef.get("url") or f"https://gcntfe9jqoe9.feishu.cn/file/{ef['token']}",
            })
            continue
        t0 = time.monotonic()
        print(f"[Upload] {fname} ({sz/1e6:.2f} MB)...", flush=True)
        res = run_cli(["drive", "+upload", "--as", "user",
                       "--file", f"./{fname}",
                       "--folder-token", folder_token,
                       "--name", fname,
                       "--format", "json"], cwd=STAGE)
        rd = res.get("data", res)
        tok = rd.get("file_token") or rd.get("token")
        url = rd.get("url") or (f"https://gcntfe9jqoe9.feishu.cn/file/{tok}" if tok else None)
        print(f"  -> OK in {time.monotonic()-t0:.1f}s token={tok}", flush=True)
        uploaded_records.append({
            "name": fname, "category": cat, "size_bytes": sz, "sha256": digest,
            "token": tok, "url": url,
        })

    # 4. Update manifest.json with feishu_drive folder_url + files list
    mf_path = EXP / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["feishu_drive"] = {
        "folder_token": folder_token,
        "folder_url": folder_url,
        "uploaded_at": "2026-12-20",
        "total_uploaded_files": len(uploaded_records),
        "total_uploaded_bytes": sum(r["size_bytes"] for r in uploaded_records),
        "excluded_regenerable_note": "Excluded mav2 camera/mesh/*.obj (3.57 GB), pi3 point_maps/*.npy (691 MB), and duplicate intermediate/mav2 input video copies (75 MB); retained locally on disk.",
        "files": uploaded_records,
    }
    mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== DONE: {folder_url} ({len(uploaded_records)} files, {sum(r['size_bytes'] for r in uploaded_records)/1e6:.1f} MB) ===", flush=True)


if __name__ == "__main__":
    main()
