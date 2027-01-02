#!/usr/bin/env python3
"""将 ICAN 实验档案同步到飞书多维表格。"""

import argparse
from contextlib import contextmanager
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
BASE = "GjbQbGa9NaQ9L4sBNF1cvpK0nQf"
TABLE = "tblRNN5L0v7cYfqD"
REPO = "https://github.com/Sakiko-Anon/ICAN-Research"
MODULES = {
    "motionbridge": "MotionBridge",
    "unimate": "UniMate",
    "dancingbox": "DancingBox",
    "box2unimate_a": "Box2UniMate_A",
    "box2topx": "Box2UniMate_A",
    "mocapanything_v2": "MoCapAnything V2",
    "mocapanything_v2_setup": "MoCapAnything V2",
    "mocapanything v2": "MoCapAnything V2",
    "mogen_comparison": "Box2UniMate_A",
}
REPORTS = (
    "REPORT_zh.md", "REPORT.md", "SETUP_REPORT.md", "reports/FINAL_REPORT.md",
    "kimi-followup/REPORT_zh.md", "delivery/SETUP_REPORT.md",
)
MANIFESTS = (
    "manifest.json", "run.json", "RUN_MANIFEST.json", "media/manifest.json",
    "preview_manifest_primary.json", "verification.json", "kimi-followup/preview_manifest.json",
)
URL_FIELD_LABELS = {
    "GitHub 实验报告": "查看报告",
    "实验产物索引": "查看产物索引",
    "GitHub 实验目录": "查看目录",
    "GitHub README": "查看 README",
    "最终产物及预览": "查看预览",
    "飞书云盘档案": "查看云盘大文件",
}
RUN_ID = re.compile(r"^\d{8}-[\w.-]+$", re.ASCII)
STATUSES = {"运行完成", "运行受阻", "未执行", "待复核", "进行中"}


class SyncError(Exception):
    pass


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise SyncError(f"{path} 应为 JSON 对象")
    return value


def first_file(directory, names):
    return next((directory / name for name in names if (directory / name).is_file()), None)


def report_excerpt(path):
    title = summary = ""
    if path:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("# ") and not title:
                title = line[2:].strip()
            elif line and not line.startswith(("#", "|", "-", "*", "[", "!", "`", ">", "<")):
                summary = line[:320]
                break
    return title, summary


def relative(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError as error:
        raise SyncError(f"路径超出工作区：{path}") from error


def git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, encoding="utf-8", errors="replace"
    )


def github_link(path, archive_sha):
    if path is None or not archive_sha:
        return None
    name = relative(path)
    if git("cat-file", "-e", f"{archive_sha}:{name}").returncode != 0:
        return None
    if git("diff", "--quiet", archive_sha, "--", name).returncode != 0:
        return None
    last_change = git("log", "-1", "--format=%H", archive_sha, "--", name)
    commit = last_change.stdout.strip() if last_change.returncode == 0 else ""
    return f"{REPO}/blob/{commit or archive_sha}/{quote(name, safe='/')}"


def github_dir_link(path, archive_sha):
    if path is None or not archive_sha:
        return None
    name = relative(path)
    if git("cat-file", "-e", f"{archive_sha}:{name}").returncode != 0:
        return None
    last_change = git("log", "-1", "--format=%H", archive_sha, "--", name)
    commit = last_change.stdout.strip() if last_change.returncode == 0 else ""
    return f"{REPO}/tree/{commit or archive_sha}/{quote(name, safe='/')}"


def validate_https_url(url, experiment_id):
    if url is None:
        return None
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise SyncError(f"{experiment_id} 的链接须为团队可访问的 HTTPS 链接：{url}")
    return url


def run_fields(directory, module, archive_sha):
    manifest_std = directory / "manifest.json"
    std_info = read_json(manifest_std) if manifest_std.is_file() else {}
    legacy_manifest = first_file(directory, ("run.json", "RUN_MANIFEST.json"))
    info = read_json(legacy_manifest) if legacy_manifest else {}
    meta = info.get("feishu_sync", {})
    if not isinstance(meta, dict):
        raise SyncError(f"{legacy_manifest} 中的 feishu_sync 应为对象")
    report = first_file(directory, REPORTS)
    readme = first_file(directory, ("README.md",))
    plan = first_file(directory, ("PLAN.md", "README.md"))
    title, summary = report_excerpt(report or plan)
    experiment_id = std_info.get("run_id") or info.get("run_id") or info.get("run") or directory.name
    validation = info.get("validation") or {}
    if not isinstance(validation, dict):
        validation = {}
    execution = info.get("execution") or std_info.get("execution") or {}
    if not isinstance(execution, dict):
        execution = {}
    status = meta.get("status") or std_info.get("status")
    if status not in STATUSES:
        status = None
    exit_code = directory / "logs/exit-code.txt"
    if status is None:
        if exit_code.is_file():
            status = "运行完成" if int(exit_code.read_text(encoding="ascii").strip()) == 0 else "运行受阻"
        elif not report and not info.get("argv") and (plan or legacy_manifest) and not info.get("outputs") and validation.get("technical") in (None, "not_run"):
            status = "未执行"
    if status is not None and status not in STATUSES:
        raise SyncError(f"{experiment_id} 的运行状态无法识别：{status}")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise SyncError(f"{directory} 的实验 ID 无效")
    archive_path = report or plan or manifest_std or legacy_manifest or directory

    drive_meta = std_info.get("feishu_drive") or {}
    drive_url = validate_https_url(drive_meta.get("folder_url") or meta.get("artifacts_url"), experiment_id)

    artifact_url = next((link for name in MANIFESTS if (directory / name).is_file()
                         if (link := github_link(directory / name, archive_sha))), None)
    preview_rel = std_info.get("primary_preview")
    preview_url = None
    if preview_rel and (directory / preview_rel).is_file():
        preview_url = github_link(directory / preview_rel, archive_sha)
    if not preview_url:
        outputs_readme = directory / "outputs/README.md"
        if outputs_readme.is_file():
            preview_url = github_link(outputs_readme, archive_sha)
    if not preview_url and drive_meta.get("primary_preview_url"):
        preview_url = validate_https_url(drive_meta["primary_preview_url"], experiment_id)

    evidence_lines = []
    for candidate in ("README.md", "COMMANDS.md", "commands.md", "manifest.json", "run.json", "RUN_MANIFEST.json", "verification.json", "outputs/README.md"):
        if (directory / candidate).is_file():
            rel_c = relative(directory / candidate)
            if rel_c not in evidence_lines:
                evidence_lines.append(rel_c)
    if preview_rel and (directory / preview_rel).is_file():
        rel_p = relative(directory / preview_rel)
        if rel_p not in evidence_lines:
            evidence_lines.append(rel_p)
    if drive_url:
        evidence_lines.append(f"飞书云盘: {drive_url}")

    run_date = meta.get("date") or std_info.get("date")
    if not run_date and RUN_ID.fullmatch(experiment_id):
        run_date = f"{experiment_id[:4]}-{experiment_id[4:6]}-{experiment_id[6:8]}"
    return {
        "实验 ID": experiment_id.strip(),
        "实验名称": meta.get("title") or std_info.get("title") or title or experiment_id,
        "模块": [MODULES.get(str(info.get("project") or std_info.get("project") or module).casefold(), MODULES[module])],
        "档案摘要": meta.get("summary") or std_info.get("summary") or summary,
        "运行状态": [status] if status else None,
        "实验日期": date.fromisoformat(run_date).isoformat() + " 00:00" if run_date else None,
        "源相对路径": relative(archive_path),
        "代码版本": execution.get("code_revision"),
        "GitHub 实验目录": github_dir_link(directory, archive_sha),
        "GitHub README": github_link(readme, archive_sha),
        "GitHub 实验报告": github_link(report or plan, archive_sha),
        "实验产物索引": artifact_url or drive_url,
        "最终产物及预览": preview_url,
        "飞书云盘档案": drive_url,
        "补充证据路径": "\n".join(evidence_lines) if evidence_lines else None,
    }


def scan(directory, archive_sha):
    index = directory / "runs.json"
    if index.is_file():
        for entry in read_json(index)["runs"]:
            if (directory / entry["project"] / entry["id"]).is_dir():
                continue
            report = ROOT / entry["refs"][0]["path"]
            artifact = next((ROOT / ref["path"] for ref in entry["refs"]
                             if "清单" in ref["label"] and (ROOT / ref["path"]).is_file()), index)
            exp_dir = ROOT / entry["dir"] if entry.get("dir") else report.parent
            readme_path = ROOT / entry["readme"] if entry.get("readme") else None
            preview_path = ROOT / entry["preview"] if entry.get("preview") else None
            drive_url = validate_https_url(entry.get("feishu_drive_url"), entry["id"])
            preview_url = github_link(preview_path, archive_sha) if preview_path and preview_path.is_file() else None
            if not preview_url and entry.get("preview_feishu_url"):
                preview_url = validate_https_url(entry["preview_feishu_url"], entry["id"])
            extra = [ref["path"] for ref in entry["refs"]]
            if drive_url:
                extra.append(f"飞书云盘: {drive_url}")
            yield {
                "实验 ID": entry["id"],
                "实验名称": entry["title"],
                "模块": [MODULES[entry["project"].casefold()]],
                "档案摘要": entry["technical"],
                "实验日期": f"{entry['id'][:4]}-{entry['id'][4:6]}-{entry['id'][6:8]} 00:00",
                "源相对路径": relative(report),
                "GitHub 实验目录": github_dir_link(exp_dir, archive_sha),
                "GitHub README": github_link(readme_path, archive_sha) if readme_path and readme_path.is_file() else github_link(index.parent / "README.md", archive_sha),
                "GitHub 实验报告": github_link(report, archive_sha),
                "实验产物索引": github_link(artifact, archive_sha),
                "最终产物及预览": preview_url,
                "飞书云盘档案": drive_url,
                "补充证据路径": "\n".join(extra),
            }
    name = directory.name.casefold()
    if name == "mocapanything_v2_setup":
        yield run_fields(directory, name, archive_sha)
        for child in sorted(directory.iterdir()):
            if child.is_dir() and not child.is_symlink() and RUN_ID.fullmatch(child.name):
                yield from scan(child, archive_sha)
        return
    if RUN_ID.fullmatch(name) or (directory / "run.json").is_file() or (directory / "manifest.json").is_file():
        module = name if name in MODULES else directory.parent.name.casefold()
        if module not in MODULES:
            raise SyncError(f"无法判断实验模块：{directory}")
        yield run_fields(directory, module, archive_sha)
        return
    for child in sorted(directory.iterdir()):
        if not child.is_dir() or child.is_symlink() or child.name.startswith(("_", ".")):
            continue
        if child.name.casefold() in MODULES or (name in MODULES and RUN_ID.fullmatch(child.name)):
            yield from scan(child, archive_sha)


def cli_path(explicit):
    path = shutil.which(explicit or "lark-cli")
    if path and Path(path).suffix.lower() in {".cmd", ".bat", ".ps1"}:
        native = Path(path).parent / "node_modules/@larksuite/cli/bin/lark-cli.exe"
        path = str(native) if native.is_file() else None
    if not path:
        raise SyncError("找不到 Lark CLI 原生程序，请安装 Lark CLI 或用 --cli 指定可执行文件")
    return path


def lark(args, action, *flags):
    result = subprocess.run(
        [args.cli, "--profile", args.profile, "base", action, "--as", "user",
         "--base-token", args.base, "--table-id", args.table, "--format", "json", *flags],
        capture_output=True, encoding="utf-8", errors="replace", timeout=90,
    )
    if result.returncode != 0:
        raise SyncError(f"飞书 {action} 失败（{result.returncode}）：{result.stderr.strip() or result.stdout.strip()}")
    payload = json.loads(result.stdout)
    if payload.get("ok") is not True or not isinstance(payload.get("data"), dict):
        raise SyncError(f"飞书 {action} 未返回成功结果")
    return payload["data"]


def list_records(args, names):
    records = {}
    offset = 0
    projection = [arg for name in sorted(names) for arg in ("--field-id", name)]
    while True:
        page = lark(args, "+record-list", "--limit", "200", "--offset", str(offset), *projection)
        fields = page["fields"]
        if "实验 ID" not in fields:
            raise SyncError("飞书实验表缺少实验 ID 字段")
        for record_id, row in zip(page["record_id_list"], page["data"], strict=True):
            record = dict(zip(fields, row, strict=True))
            experiment_id = (record.get("实验 ID") or "").strip()
            if not experiment_id:
                continue
            if experiment_id in records:
                raise SyncError(f"飞书已有重复实验 ID：{experiment_id}。请先核对此 ID 的记录。")
            records[experiment_id] = record_id, record
        if not page["has_more"]:
            return records
        next_offset = page.get("next_offset", offset + len(page["data"]))
        if next_offset <= offset:
            raise SyncError("飞书分页未前进，已停止以免误建重复记录")
        offset = next_offset


@contextmanager
def write_lock(args):
    key = hashlib.sha256(f"{args.base}/{args.table}".encode()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"ican-feishu-{key}.lock"
    with path.open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SyncError("本机已有实验同步在运行，请稍后重试") from error
        yield


def same_cell(name, current, desired):
    if isinstance(current, list) and len(current) == 1 and isinstance(current[0], dict):
        current = current[0].get("link") or current[0].get("text")
    if name in URL_FIELD_LABELS and isinstance(current, str):
        markdown_link = re.fullmatch(r"\[[^\]]*\]\((.*)\)", current)
        return (markdown_link.group(1) if markdown_link else current) == desired
    if name == "实验日期" and isinstance(current, str):
        return current[:10] == desired[:10]
    return current == desired


def synchronize(args, experiments):
    schema = {field["name"] for field in lark(args, "+field-list")["fields"]}
    needed = {name for fields in experiments.values() for name, value in fields.items() if value}
    if needed - schema:
        raise SyncError("飞书实验表缺少字段：" + "、".join(sorted(needed - schema)))
    records = list_records(args, needed)
    counts = {"新增": 0, "更新": 0, "无变化": 0}
    fill_only = {"实验名称", "模块", "代码版本", "源相对路径", "实验日期"}
    for experiment_id, fields in experiments.items():
        record_id, current = records.get(experiment_id, (None, {}))
        changes = {name: value for name, value in fields.items() if value
                   and not same_cell(name, current.get(name), value)
                   and not (name in fill_only and current.get(name))}
        if not record_id and fields.get("运行状态") == ["运行完成"] and "验收状态" in schema:
            changes["验收状态"] = ["待验收"]
        operation = "更新" if record_id else "新增"
        if not changes:
            operation = "无变化"
        elif not args.dry_run:
            selector = ["--record-id", record_id] if record_id else []
            if not record_id and experiment_id in list_records(args, {"实验 ID"}):
                raise SyncError(f"实验 {experiment_id} 刚由其他成员登记，请重新预览后同步")
            payload = changes.copy()
            for name, label in URL_FIELD_LABELS.items():
                if name in payload:
                    payload[name] = f"[{label}]({payload[name]})"
            lark(args, "+record-upsert", *selector, "--json", json.dumps(payload, ensure_ascii=False))
            if not record_id:
                found = False
                for attempt in range(4):
                    if attempt:
                        time.sleep(2)
                    if experiment_id in list_records(args, {"实验 ID"}):
                        found = True
                        break
                if not found:
                    raise SyncError(f"新增后未读到实验 {experiment_id}，请先查阅飞书再重试")
        counts[operation] += 1
        print(f"{operation} {experiment_id}" + (f"（{'、'.join(changes)}）" if changes else ""))
    print("，".join(f"{key} {count}" for key, count in counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "experiments", help="实验根目录、模块目录或单轮目录")
    parser.add_argument("--only", action="append", default=[], metavar="ID", help="按实验 ID 选择，可重复")
    parser.add_argument("--dry-run", action="store_true", help="只预览，无写入")
    parser.add_argument("--check-remote", action="store_true", help="dry-run 时读取飞书并展示实际差异")
    parser.add_argument("--profile", default="research")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--table", default=TABLE)
    parser.add_argument("--cli", help="Lark CLI 可执行文件路径")
    parser.add_argument("--archive-ref", default="origin/main", help="已推送的科研仓库引用，用于生成固定版本链接")
    args = parser.parse_args()
    try:
        directory = args.directory.resolve()
        relative(directory)
        if not directory.is_dir():
            raise SyncError(f"实验目录不存在：{directory}")
        archive_sha = None
        if shutil.which("git"):
            ref = git("rev-parse", "--verify", "--end-of-options", f"{args.archive_ref}^{{commit}}")
            if ref.returncode == 0:
                archive_sha = ref.stdout.strip()
        experiments = {}
        for fields in scan(directory, archive_sha):
            experiment_id = fields["实验 ID"]
            if args.only and experiment_id not in args.only:
                continue
            if experiment_id in experiments:
                raise SyncError(f"本地已有重复实验 ID：{experiment_id}")
            experiments[experiment_id] = fields
        if missing := set(args.only) - experiments.keys():
            raise SyncError("找不到选定实验：" + "、".join(sorted(missing)))
        if not experiments:
            raise SyncError(f"目录没有可识别的实验：{directory}")
        if args.dry_run and not args.check_remote:
            for fields in experiments.values():
                print(json.dumps({key: value for key, value in fields.items() if value}, ensure_ascii=False))
            print(f"本地预览 {len(experiments)} 条实验，写入 0 条。")
            return 0
        args.cli = cli_path(args.cli)
        if args.dry_run:
            synchronize(args, experiments)
            print("飞书写入 0 条。")
        else:
            with write_lock(args):
                synchronize(args, experiments)
        return 0
    except (SyncError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        print(f"同步停止：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
