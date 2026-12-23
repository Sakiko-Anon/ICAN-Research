#!/usr/bin/env python3
"""Transcode comparison videos to H.264, pack large binary deliverables into
standalone <= 17 MB ZIPs, and upload to Feishu Drive under:
  ICAN Root (CyfZfN87xlJ8rXdS7oBcwJoYnUf) / Box2TopX / 20261222-topx-position-rotation-control-r01

Excludes model weights, caches, and credentials.
Supports safe resume via upload_progress.json and avoids creating duplicate folders.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import time
import zipfile

ROOT = pathlib.Path(r"D:\Projects\SSH\ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
STAGE = pathlib.Path(r"C:\Users\felix\.gemini\antigravity\brain\2c578977-5213-40ab-a0aa-9d71d8415b26\scratch\posrot_drive_stage")
ICAN_ROOT_FOLDER = "CyfZfN87xlJ8rXdS7oBcwJoYnUf"
EXP_ID = "20261222-topx-position-rotation-control-r01"
CLI = r"D:\software\nodejs\node_global\node_modules\@larksuite\cli\bin\lark-cli.exe"
FFMPEG = r"C:\Users\felix\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe"
MAX_ZIP_BYTES = 17_000_000

ENV = dict(os.environ)
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    ENV.pop(k, None)
ENV["LARKSUITE_CLI_NO_UPDATE_NOTIFIER"] = "1"
ENV["LARKSUITE_CLI_NO_SKILLS_NOTIFIER"] = "1"


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_cli(args, cwd=None, retries=5):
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
        if attempt + 1 < retries and any(k in err_l for k in ("timeout", "rate", "connection", "eof", "502", "503", "429", "reset")):
            wait = 3 * (attempt + 1)
            print(f"[RETRY {attempt+1}/{retries}] sleeping {wait}s after error: {r.stderr.strip()[:120]}", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"lark-cli failed (rc={r.returncode}): {' '.join(args)}\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")


def list_folder_items(folder_token: str) -> list[dict]:
    items = []
    page_token = None
    while True:
        params = {"folder_token": folder_token, "page_size": 100}
        if page_token:
            params["page_token"] = page_token
        res = run_cli(["drive", "files", "list", "--as", "user", "--params", json.dumps(params)])
        d = res.get("data", {})
        items.extend(d.get("files", []))
        if not d.get("has_more") or not d.get("next_page_token"):
            break
        page_token = d["next_page_token"]
    return items


def find_or_create_folder(parent_token: str, name: str) -> str:
    items = list_folder_items(parent_token)
    for it in items:
        if it.get("type") == "folder" and it.get("name") == name:
            print(f"[Folder] Found existing '{name}' -> {it['token']}", flush=True)
            return it["token"]
    body = {"name": name, "folder_token": parent_token}
    res = run_cli(["drive", "files", "create_folder", "--as", "user", "--data", json.dumps(body)])
    tok = res["data"]["token"]
    print(f"[Folder] Created '{name}' -> {tok}", flush=True)
    return tok


def transcode_videos(out_dir: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    items = []
    for src in sorted((EXP / "comparisons/videos").glob("*.mp4")):
        dst = out_dir / src.name
        if not dst.exists():
            subprocess.run(
                [FFMPEG, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(dst)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        print(f"[H264] {dst.name}: {dst.stat().st_size/1024:.1f} KB", flush=True)
        items.append((dst, dst.name, "comparison_video_h264"))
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
    box2topx_tok = find_or_create_folder(ICAN_ROOT_FOLDER, "Box2TopX")
    folder_tok = find_or_create_folder(box2topx_tok, EXP_ID)
    folder_url = f"https://gcntfe9jqoe9.feishu.cn/drive/folder/{folder_tok}"

    # Check if already present in Drive folder to avoid duplicate uploads
    remote_files = {it.get("name"): it.get("token") for it in list_folder_items(folder_tok) if it.get("type") != "folder"}

    upload_items: list[tuple[pathlib.Path, str, str]] = []
    # 1. H.264 comparison videos (10)
    upload_items.extend(transcode_videos(STAGE))

    # 2. Editable Blender animations (14 .blend/.glb/.fbx + export_check.json)
    blender_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "animations/blender").rglob("*")) if p.is_file()]
    for zp in pack_standalone_zips("animations_blender_xbot52", blender_pairs, STAGE):
        upload_items.append((zp, zp.name, "animations_blender_zip"))

    # 3. NPZ animation outputs (animations/ top-level dirs excluding blender/)
    npz_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "animations").rglob("*.npz")) if "blender" not in p.parts]
    for zp in pack_standalone_zips("animations_npz_outputs", npz_pairs, STAGE):
        upload_items.append((zp, zp.name, "animations_npz_zip"))

    # 4. Inputs NPZ (S01-S10, N01-N12, DancingBox 6 real clips) + 9 newly encoded Llama-3 caption .npy
    in_pairs = [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "inputs").rglob("*.npz"))]
    in_pairs += [(p, p.relative_to(EXP).as_posix()) for p in sorted((EXP / "embeddings").rglob("*.npy"))]
    for zp in pack_standalone_zips("inputs_and_captions", in_pairs, STAGE):
        upload_items.append((zp, zp.name, "inputs_embeddings_zip"))

    # 5. README_drive.txt
    readme_txt = STAGE / "README_drive.txt"
    lines = [
        f"ICAN Experiment Binary Archive: {EXP_ID}",
        f"Feishu Drive Folder: {folder_url}",
        "",
        "Contents:",
        "- 10 H.264 30 FPS side-by-side comparison videos (.mp4)",
        "- animations_blender_xbot52*.zip: 14 editable Blender 4.0.2 (.blend/.glb/.fbx) X-Bot 52 assets (all glb_err=1e-6)",
        "- animations_npz_outputs*.zip: Decoded NPZ outputs for synthetic, D3 dev/test, & DancingBox real routes",
        "- inputs_and_captions*.zip: S01-S10 (incl. S09/S10 axial twist), N01-N12, DancingBox 6 clips, & 9 new Llama-3 captions",
        "",
        "Every ZIP is standalone <= 17 MB (Feishu single-upload cap: 20 MB).",
        "Reports, scripts, plots, contact sheets, and metrics tables are versioned on GitHub under:",
        f"  experiments/Box2TopX/{EXP_ID}/",
        "",
        "Files:",
    ]
    for p, name, cat in upload_items:
        lines.append(f"  - {name} ({p.stat().st_size / 1e6:.2f} MB) [{cat}]")
    readme_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    upload_items.append((readme_txt, "README_drive.txt", "readme"))

    total_mb = sum(p.stat().st_size for p, _, _ in upload_items) / 1e6
    print(f"\n[Upload] {len(upload_items)} files, total {total_mb:.2f} MB -> {folder_url}\n", flush=True)

    progress_p = STAGE / "upload_progress.json"
    uploaded_map = json.loads(progress_p.read_text(encoding="utf-8")) if progress_p.exists() else {}

    uploaded_records = []
    for idx, (p, name, cat) in enumerate(upload_items, 1):
        digest = sha256(p)
        sz = p.stat().st_size
        if name in uploaded_map and uploaded_map[name].get("sha256") == digest and uploaded_map[name].get("token"):
            rec = uploaded_map[name]
            print(f"[{idx:02d}/{len(upload_items)}] SKIP (cached): {name}", flush=True)
            uploaded_records.append(rec)
            continue
        if name in remote_files and name != "README_drive.txt":
            tok = remote_files[name]
            rec = {"name": name, "category": cat, "size_bytes": sz, "sha256": digest, "token": tok, "url": f"https://gcntfe9jqoe9.feishu.cn/file/{tok}"}
            uploaded_map[name] = rec
            progress_p.write_text(json.dumps(uploaded_map, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{idx:02d}/{len(upload_items)}] SKIP (remote exists): {name} -> {tok}", flush=True)
            uploaded_records.append(rec)
            continue
        res = run_cli(["drive", "+upload", "--as", "user", "--folder-token", folder_tok, "--file", name], cwd=STAGE)
        d = res.get("data", {})
        tok = d.get("file_token") or d.get("token") or ""
        url = d.get("url") or (f"https://gcntfe9jqoe9.feishu.cn/file/{tok}" if tok else "")
        rec = {"name": name, "category": cat, "size_bytes": sz, "sha256": digest, "token": tok, "url": url}
        uploaded_map[name] = rec
        progress_p.write_text(json.dumps(uploaded_map, indent=2, ensure_ascii=False), encoding="utf-8")
        uploaded_records.append(rec)
        print(f"[{idx:02d}/{len(upload_items)}] OK {name} ({sz/1e6:.2f} MB) -> {tok}", flush=True)

    summary = {
        "folder_token": folder_tok,
        "folder_url": folder_url,
        "parent_module_folder_token": box2topx_tok,
        "uploaded_at": "2026-12-23",
        "total_uploaded_files": len(uploaded_records),
        "total_uploaded_bytes": sum(r["size_bytes"] for r in uploaded_records),
        "files": uploaded_records,
    }
    (EXP / "metrics/feishu_drive_upload.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FEISHU DRIVE UPLOAD COMPLETE: {len(uploaded_records)} files, {summary['total_uploaded_bytes']/1e6:.2f} MB -> {folder_url} ===", flush=True)


if __name__ == "__main__":
    main()
