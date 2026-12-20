#!/usr/bin/env python3
"""Upload all 20261220-simple-motion-comparison-r01 deliverables to Feishu Drive (<=17 MB per file).

Transcoded H.264 MP4s (7.7 MB total) stream natively in Feishu browser.
Every ZIP archive is a standalone, independently extractable ZIP <= 17 MB (under Feishu's 20 MB single-upload limit).
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import time
import zipfile

ROOT = pathlib.Path(r"D:\Projects\SSH\ican")
EXP = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01"
STAGE = pathlib.Path(r"C:\Users\felix\.gemini\antigravity\brain\2c578977-5213-40ab-a0aa-9d71d8415b26\scratch\drive_stage_v2")
OLD_STAGE = pathlib.Path(r"C:\Users\felix\.gemini\antigravity\brain\2c578977-5213-40ab-a0aa-9d71d8415b26\scratch\drive_stage")
FOLDER_TOKEN = "D8aBfQMmflf6jjdsuTpcReXOnCc"
FOLDER_URL = f"https://gcntfe9jqoe9.feishu.cn/drive/folder/{FOLDER_TOKEN}"
CLI = r"D:\software\nodejs\node_global\node_modules\@larksuite\cli\bin\lark-cli.exe"
ENV = dict(os.environ, LARKSUITE_CLI_NO_UPDATE_NOTIFIER="1", LARKSUITE_CLI_NO_SKILLS_NOTIFIER="1")
MAX_ZIP_BYTES = 17_000_000  # stay safely under 20 MB upload_all limit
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


def run_cli(args, cwd=None, retries=3):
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
            return json.loads(r.stdout)
        if attempt + 1 < retries and ("timeout" in r.stderr.lower() or "rate" in r.stderr.lower() or "connection" in r.stderr.lower()):
            time.sleep(2 * (attempt + 1))
            continue
        raise RuntimeError(f"lark-cli failed (rc={r.returncode}): {' '.join(args)}\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")


def pack_standalone_zips(prefix: str, pairs: list[tuple[pathlib.Path, str]], out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Pack (src_path, arcname) pairs into standalone extractable ZIPs each <= MAX_ZIP_BYTES."""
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
        # Flush check: if zip already >= MAX_ZIP_BYTES - 1.5 MB, close it and start next part
        if cur_path.stat().st_size >= MAX_ZIP_BYTES - 2_000_000:
            zf.close()
            zf = None
            part += 1
    if zf is not None:
        zf.close()
    # If only 1 part, rename cleanly without _part01
    if len(out_zips) == 1:
        single = out_dir / f"{prefix}.zip"
        if single.exists():
            single.unlink()
        out_zips[0].rename(single)
        out_zips = [single]
    # Double-check all parts < 19.5 MB
    for zp in out_zips:
        sz = zp.stat().st_size
        assert sz < 19_500_000, f"ZIP too big: {zp.name} = {sz/1e6:.2f} MB"
        print(f"[ZIP] {zp.name}: {sz/1e6:.2f} MB", flush=True)
    return out_zips


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    upload_items = []

    # 1. Copy H.264 transcoded browser-ready MP4s
    for mp in sorted(OLD_STAGE.glob("*_h264.mp4")):
        clean_name = mp.name.replace("_h264.mp4", ".mp4")
        dst = STAGE / clean_name
        shutil.copy2(mp, dst)
        upload_items.append((dst, clean_name, "comparison_video_h264"))

    # 2. Pack each video's animations (blend/glb/fbx/npz/json) into standalone <=17 MB ZIPs
    for v in VIDEOS:
        vdir = EXP / "animations" / v
        pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted(vdir.rglob("*")) if p.is_file()]
        for zp in pack_standalone_zips(f"animations_{v}", pairs, STAGE):
            upload_items.append((zp, zp.name, "animations_zip"))

    # 3. Pack compact MoCap (bboxes, masks, tracks, camera poses, MAV2 bvh/npy/mp4)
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
    for zp in pack_standalone_zips("mocap_compact", mocap_pairs, STAGE):
        upload_items.append((zp, zp.name, "mocap_compact_zip"))

    # 4. Pack intermediate features
    inter_pairs = [
        (p, p.relative_to(EXP).as_posix())
        for p in sorted((EXP / "intermediate").rglob("*"))
        if p.is_file() and not p.relative_to(EXP).as_posix().startswith("intermediate/mav2/")
    ]
    for zp in pack_standalone_zips("intermediate_features", inter_pairs, STAGE):
        upload_items.append((zp, zp.name, "intermediate_features_zip"))

    # 5. README note
    readme_p = STAGE / "README_drive.txt"
    readme_p.write_text(
        "20261220-simple-motion-comparison-r01 大体积二进制产物档案\n"
        "GitHub 报告: https://github.com/Sakiko-Anon/ICAN-Research/blob/caa6850/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/REPORT_zh.md\n\n"
        "目录说明（所有 ZIP 均为可独立解压的完整分卷，单文件 <= 19.5 MB 以适配飞书开放 API 单文件上限）：\n"
        "- summary_overview.mp4 及 6 段 *_comparison.mp4（H.264 编码，支持飞书浏览器直接在线播放）\n"
        "- animations_<video>_part*.zip：对应视频全部 7 种方法在统一 52 关节 X-Bot 上的 .blend / .glb / .fbx / .npz 与校验 JSON\n"
        "- mocap_compact_part*.zip：6 段视频的 3D 分段包围盒/轴向量、SAM2 掩膜、CoTracker3 轨迹、Pi3 相机位姿，以及 MoCapAnything V2 输出的 52 骨 BVH/NPY/预览 MP4\n"
        "- intermediate_features.zip：UniMate 52 关节特征、DancingBox 20Hz hint 与 HumanML263 生成结果、X-Bot LBS 网格缓存\n\n"
        "未上传的可再生/重复大文件（仍保留于本机 D:\\Projects\\SSH\\ican\\experiments\\mogen_comparison\\20261220-simple-motion-comparison-r01）：\n"
        "- mocap/*/mav2_raw/.../camera/mesh/*.obj（1,030 帧原始网格，3.57 GB）\n"
        "- mocap/*/pi3_work/point_maps/*.npy（170 帧原始点云，691 MB）\n"
        "- intermediate/mav2/videos_*/*.mp4（原视频副本，75 MB）\n",
        encoding="utf-8",
    )
    upload_items.append((readme_p, readme_p.name, "readme"))

    total_mb = sum(p.stat().st_size for p, _, _ in upload_items) / 1e6
    print(f"[Plan] {len(upload_items)} files, total = {total_mb:.1f} MB -> {FOLDER_URL}", flush=True)

    # Check existing files in folder
    flst = run_cli(["drive", "files", "list", "--as", "user", "--params",
                    json.dumps({"folder_token": FOLDER_TOKEN, "page_size": 200}), "--format", "json"])
    existing = {f["name"]: f for f in flst.get("data", {}).get("files", [])}

    uploaded_records = []
    for i, (path, fname, cat) in enumerate(upload_items, 1):
        sz = path.stat().st_size
        digest = sha256(path)
        if fname in existing:
            ef = existing[fname]
            print(f"[{i:02d}/{len(upload_items)}] SKIP existing {fname}", flush=True)
            uploaded_records.append({
                "name": fname, "category": cat, "size_bytes": sz, "sha256": digest,
                "token": ef["token"], "url": ef.get("url") or f"https://gcntfe9jqoe9.feishu.cn/file/{ef['token']}",
            })
            continue
        t0 = time.monotonic()
        print(f"[{i:02d}/{len(upload_items)}] Upload {fname} ({sz/1e6:.2f} MB)...", flush=True)
        res = run_cli(["drive", "+upload", "--as", "user",
                       "--file", f"./{fname}",
                       "--folder-token", FOLDER_TOKEN,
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

    # Update manifest.json
    mf_path = EXP / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["feishu_drive"] = {
        "folder_token": FOLDER_TOKEN,
        "folder_url": FOLDER_URL,
        "uploaded_at": "2026-12-20",
        "total_uploaded_files": len(uploaded_records),
        "total_uploaded_bytes": sum(r["size_bytes"] for r in uploaded_records),
        "excluded_regenerable_note": "Excluded mav2 camera/mesh/*.obj (3.57 GB), pi3 point_maps/*.npy (691 MB), and duplicate intermediate/mav2 input video copies (75 MB); retained locally on disk.",
        "files": uploaded_records,
    }
    mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== ALL {len(uploaded_records)} FILES UPLOADED ({total_mb:.1f} MB) -> {FOLDER_URL} ===", flush=True)


if __name__ == "__main__":
    main()
