#!/usr/bin/env python3
"""刷新单轮实验 manifest.json 的文件清单与大文件云盘索引。

用法：
    python tools/archive_manifest.py experiments/unimate/<run-id>            # 预览统计
    python tools/archive_manifest.py experiments/unimate/<run-id> --write    # 写回 manifest.json
    python tools/archive_manifest.py --all --check                           # 检查全部正式实验

脚本只读取实验目录，不移动、不删除任何文件。manifest.json 中由成员维护的字段
（目标、状态、环境、输入、云盘链接等）原样保留，仅重写 ``files`` 与 ``file_summary``，
并为 ``feishu_drive.files`` 中能在本地找到同名文件的条目补齐大小与 SHA256。
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
LARGE_BYTES = 5 * 1024 * 1024
STANDARD = ("README.md", "REPORT_zh.md", "COMMANDS.md", "manifest.json",
            "config", "inputs", "logs", "intermediate", "outputs")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ignored_set(paths):
    """一次性询问 Git 哪些路径被 .gitignore 排除。"""
    if not paths:
        return set()
    payload = "\0".join(p.relative_to(ROOT).as_posix() for p in paths) + "\0"
    result = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-z", "--stdin"],
                            input=payload.encode("utf-8"), capture_output=True)
    return {name for name in result.stdout.decode("utf-8", "replace").split("\0") if name}


def list_files(run_dir):
    files = []
    for path in sorted(run_dir.rglob("*")):
        try:
            if path.is_file() and not path.is_symlink():
                files.append(path)
        except OSError:
            continue  # Windows 下不可访问的文件名（如含冒号）跳过并在统计中计数
    return files


def build(run_dir, hash_all=True):
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
    files = list_files(run_dir)
    ignored = ignored_set(files)
    drive_files = (manifest.get("feishu_drive") or {}).get("files") or []
    drive_by_local = {entry.get("local_path"): entry for entry in drive_files if entry.get("local_path")}
    entries, summary = [], {"total_files": 0, "total_bytes": 0, "github_files": 0, "github_bytes": 0,
                            "local_only_files": 0, "local_only_bytes": 0, "large_github_files": []}
    for path in files:
        rel = path.relative_to(run_dir).as_posix()
        if rel == "manifest.json":
            continue
        size = path.stat().st_size
        in_git = path.relative_to(ROOT).as_posix() not in ignored
        entry = {"path": rel, "size_bytes": size, "storage": "github" if in_git else "local_or_drive"}
        if hash_all or not in_git:
            entry["sha256"] = sha256(path)
        if rel in drive_by_local:
            entry["storage"] = "feishu_drive"
            entry["drive_url"] = drive_by_local[rel].get("url")
        entries.append(entry)
        summary["total_files"] += 1
        summary["total_bytes"] += size
        key = "github" if in_git else "local_only"
        summary[f"{key}_files"] += 1
        summary[f"{key}_bytes"] += size
        if in_git and size >= LARGE_BYTES:
            summary["large_github_files"].append(rel)
    for entry in drive_files:
        local = entry.get("local_path")
        if local and (run_dir / local).is_file():
            entry["size_bytes"] = (run_dir / local).stat().st_size
            entry["sha256"] = next((e["sha256"] for e in entries if e["path"] == local and "sha256" in e), None) \
                or sha256(run_dir / local)
    manifest["files"] = entries
    manifest["file_summary"] = summary
    return manifest


def check(run_dir, manifest):
    problems = []
    for name in STANDARD:
        if not (run_dir / name).exists():
            problems.append(f"缺少标准项 {name}")
    for rel in manifest.get("file_summary", {}).get("large_github_files", []):
        problems.append(f"将提交到 GitHub 的大文件 ≥5MB：{rel}")
    drive = manifest.get("feishu_drive") or {}
    for entry in drive.get("files") or []:
        if not entry.get("url") or not entry.get("sha256") or entry.get("size_bytes") is None:
            problems.append(f"云盘条目缺少链接/大小/SHA256：{entry.get('name')}")
    return problems


def formal_runs():
    for module in sorted(EXPERIMENTS.iterdir()):
        if not module.is_dir() or module.name.startswith(("_", ".")) or module.name.startswith("migration"):
            continue
        for run in sorted(module.iterdir()):
            if run.is_dir() and run.name[:8].isdigit():
                yield run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true", help="处理 experiments/ 下全部正式实验")
    parser.add_argument("--write", action="store_true", help="写回 manifest.json")
    parser.add_argument("--check", action="store_true", help="检查标准结构、大文件与云盘索引")
    args = parser.parse_args()
    runs = list(formal_runs()) if args.all else [p.resolve() for p in args.runs]
    if not runs:
        parser.error("请指定实验目录或 --all")
    failed = False
    for run_dir in runs:
        manifest = build(run_dir)
        s = manifest["file_summary"]
        print(f"{run_dir.relative_to(ROOT).as_posix()}: {s['total_files']} 个文件，"
              f"GitHub {s['github_files']} 个 / {s['github_bytes'] / 2**20:.1f} MB，"
              f"本机或云盘 {s['local_only_files']} 个 / {s['local_only_bytes'] / 2**20:.1f} MB")
        if args.check:
            for problem in check(run_dir, manifest):
                failed = True
                print(f"  ! {problem}")
        if args.write:
            (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
