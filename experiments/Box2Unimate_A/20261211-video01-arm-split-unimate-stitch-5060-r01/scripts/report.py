"""Record measured outcomes and assemble the experiment index."""
import csv
from datetime import datetime
import hashlib
import json

from measure import CFG, GROUPS, METHODS, RUN


def read(path):
    return json.loads((RUN/path).read_text(encoding="utf-8-sig"))


def write(path, text):
    (RUN/path).write_text(text.rstrip()+"\n",encoding="utf8",newline="\n")


def main():
    with (RUN/"outputs/metrics.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    med=read("outputs/video_readback.json")
    drive=read("cache/drive_index.json")
    drive_files={f["name"]: f["url"] for f in drive["files"]}
    assert len(rows)==12 and set(med)=={f"{g}_comparison.mp4" for g in GROUPS}
    assert all(r["export"]=="PASS" for r in rows)
    stitched=[r for r in rows if r["method"]!="hard_cut"]
    passes={method:sum(r["continuous"]=="PASS" for r in rows if r["method"]==method)
            for method in METHODS[1:]}
    retained=sum(r["proxy_retention"]=="PASS" for r in stitched)
    new_errors=[float(r["world_wrist_RMS_BU"]) for r in rows]
    old_errors=[float(r["whole_arm_old_world_wrist_RMS_BU"]) for r in rows]
    improved=sum(new<old for new,old in zip(new_errors,old_errors))
    smallest=rows[new_errors.index(min(new_errors))]
    residual=max(float(r["measured_lock_RIC_max_BU"]) for r in rows if r["measured_lock_RIC_max_BU"])
    locked=[r for r in rows if r["measured_lock_RIC_max_BU"]]
    lock_fk_values=[float(r["requested_anchor_FK_RMS_BU"]) for r in locked]
    groups=[read(f"conditioned_sliding/{g}/run_timing.json") for g in GROUPS]
    slide_windows=[w for g in GROUPS for w in read(f"conditioned_sliding/{g}/status.json")["windows"]]
    hard_status=[read(f"hard_cut/{g}/status.json") for g in GROUPS]
    held=max(w["overlap_fk_max_BU"] for w in slide_windows)
    keep=max(w["combined_normalized_abs"] for w in slide_windows)
    peak_mib=max(x["peak_reserved_bytes"] for x in groups+hard_status)/2**20
    export_max=max(float(r[c]) for r in rows for c in ("glb_roundtrip_max_BU","fbx_roundtrip_max_BU"))
    names=("硬切","余弦/SLERP","FK 滑窗")
    lines=["| 组 | 方法 | 旧整臂→新分臂腕 RMS（BU） | 新分臂根对齐腕 RMS（BU） | 最大接缝步（BU） | 连续性 |",
           "| --- | --- | ---: | ---: | ---: | --- |"]
    for r,old,new in zip(rows,old_errors,new_errors):
        m=names[METHODS.index(r["method"])]
        lines.append(f'| {r["group"]} | {m} | {old:.3f} → {new:.3f} | {float(r["root_relative_wrist_RMS_BU"]):.3f} | {float(r["cut_region_max_wrist_BU"]):.3f} | {r["continuous"]} |')
    table="\n".join(lines)
    stat=(f"在同一批 115 个有双段观测支撑的姿态上，对同一分臂腕代理评分，"
          f"分臂输入令 {improved}/12 路世界腕 RMS 下降。新结果的 RMS 为 {min(new_errors):.3f}–{max(new_errors):.3f} BU。"
          f"低值为 {smallest['group']} / {smallest['method']}。"
          f"余弦/SLERP 连续性通过 {passes['overlap_blend']}/4，FK 条件滑窗通过 {passes['conditioned_sliding']}/4。")
    urls="\n".join(f'- {g} [同步视频]({drive_files[g+"_comparison.mp4"]}) · [X-Bot GLB/FBX]({drive_files[g+"_xbots.zip"]}) · [解码轨]({drive_files[g+"_decoded_motion.zip"]})'
                   for g in GROUPS)
    report=f"""# video_01 分臂输入复跑 UniMate 拼接

**执行 PASS。** Dense/Sparse × Seed 42/43 均完成新的独立窗采样、余弦/SLERP 及 FK 条件滑窗，共 12 条动画。全部为 371 姿态、30 FPS、52 关节，GLB/FBX 最大回读误差 {export_max:.3g} BU。四条同步视频均完整解码。

{stat}

## 输入与设计

B1 分段框的上臂、前臂分别有 100/186、73/186 个 15 Hz 样本通过门控，两段同时通过为 61/186。按 S=2M 保留原时轴，额外 54 个奇数姿态有双端支撑。Dense 对 115 行锁定腕 RIC，Sparse 用原每八行及逐窗首尾锚的取法锁 22 行。两者最后一个可用腕条件均在 S230。早前整臂版本的 Dense 腕条件覆盖 262 行。

用上臂中心至前臂中心的方向消除两个框主轴的符号歧义。将主轴变换到 X-Bot 坐标，再按冻结肩锚和骨长计算肘与腕。只有腕代理 RIC 位置进入模型外部约束。躯干数据沿用旧版的根高度与朝向锁，肩肘参考只用于确定性代理和评估。最长支撑段内部可插值，跨缺口的腕条件为空。前臂主轴在一帧接近垂直于中心连线，符号稳定性有限。现存可见点能与投影轴直接核对的只有 5 对，方向差为 1.17°–12.55°。这是源图像平面的方向复核。

沿用 EMA checkpoint、同一 prompt、50 步 Euler、CFG 3、60 特征窗与 15 重叠。滑窗直接沿用 12 月 10 日已选的 FK 重编码策略。每组硬切与滑窗共用同种子首窗，完整采样张量逐元素相同。两窗冒烟生成 106 姿态，随后跑正式四组。与整臂结果对照时，腕代理定义和腕条件覆盖同时改变；本轮差值不能单独归因于主轴几何。

[输入哈希](inputs/source_manifest.json) · [逐帧支撑](outputs/observations.csv) · [图像方向复核](outputs/source_visible_direction.csv)

## 轨迹和接缝

{table}

两个拼接方法的腕代理保持门槛共通过 {retained}/8。比较分母分别取当前分臂硬切的 61 个原采样、54 个有双端支撑的奇数帧及合计。连续性按原 80% 降幅和硬切非接缝 P95 三倍判定。新硬切采用七个实际切点，拼接方法检查所有 112 个重叠区步。完整表另含最大加速度、jerk、非目标右腕运动和尾部未受腕条件控制的最大步长。Dense-43 同步视频的 S195 是有双端支撑的举臂帧。原片肩侧上臂已抬高，分臂和整臂三路生成的解剖左臂仍偏下，腕代理 RMS 的小幅下降未恢复这处动作。

条件滑窗重叠的 FK 最大残差 {held:.3g} BU，已锁归一化通道残差 {keep:.3g}。所有硬切及滑窗实际保留的外部腕 RIC 行，在原特征上最大残差 {residual:.3g} BU。同一组外部腕条件帧的根对齐 FK 腕 RMS 仍有 {min(lock_fk_values):.3f}–{max(lock_fk_values):.3f} BU。导出的长尾在 S231–370 没有双段腕观测，整体播放可见该区行为，无法据此验证实拍保真。窗口执行峰值 CUDA reserved 为 {peak_mib:.0f} MiB。

[指标 CSV](outputs/metrics.csv) · [逐帧轨迹](outputs/trajectories.csv) · [七处退出步](outputs/seams.csv) · [云盘目录]({drive["folder_url"]})

![分臂轴与生成上臂轨迹](outputs/split_angle_comparison.png)

## 交付

{urls}

[条件与分臂代理]({drive_files["conditions_and_reference.zip"]}) · [逐组窗口张量]({drive["folder_url"]}) · [压缩包内文件校验](outputs/package_index.json)
"""
    write("REPORT_zh.md",report)
    write("README.md",f"""# 分臂输入 UniMate 拼接复跑

执行完成，12 条 X-Bot 动画和四条同步视频已回读。{stat}

{urls}

[正式报告](REPORT_zh.md) · [复现](COMMANDS.md) · [指标](outputs/metrics.csv) · [输入](inputs/source_manifest.json) · [归档]({drive["folder_url"]})

![源支撑与生成左上臂角度](outputs/split_angle_comparison.png)
""")
    write("run.json",json.dumps({"run_id":CFG["experiment"],"project":"Box2UniMate_A","task_id":CFG["task_id"],
            "research_question":CFG["research_question"],"execution":{"code_revision":CFG["code_sha"],"status":"complete",
            "finished_local":datetime.now().astimezone().isoformat(timespec="seconds")},
            "validation":{"technical":"pass","continuity":passes,"proxy_retained":retained,
                          "new_wrist_error_improves_tracks":improved}, "config":"config/protocol.json"},
            indent=2,ensure_ascii=False))
    manifest={"run_id":CFG["experiment"],"title":"video_01 上下臂输入复跑 UniMate 拼接","project":"Box2UniMate_A",
              "status":"运行完成","date":"2026-12-11","summary":stat,"primary_preview":"outputs/split_angle_comparison.png",
              "execution":{"code_revision":CFG["code_sha"]},"feishu_drive":drive}
    write("manifest.json",json.dumps(manifest,indent=2,ensure_ascii=False))
    entries=[]
    for path in sorted(RUN.rglob("*")):
        rel=path.relative_to(RUN)
        if not path.is_file() or "cache" in rel.parts or "smoke_dense_42" in rel.parts or path.name in ("manifest.json","SHA256SUMS.txt"):
            continue
        if path.suffix in {".md",".json",".py",".ps1",".csv",".log",".txt"} or path.name in (".gitattributes",".gitignore"):
            before=path.read_bytes()
            after=before.replace(b"\r\n",b"\n")
            if path.suffix in {".py",".ps1",".log"}:
                after=b"\n".join(l.rstrip() for l in after.splitlines()).rstrip()+b"\n"
            if before!=after:
                path.write_bytes(after)
        with path.open("rb") as f:
            entries.append(f"{hashlib.file_digest(f,'sha256').hexdigest()}  {rel.as_posix()}")
    write("SHA256SUMS.txt","\n".join(entries))
    print(stat,flush=True)


if __name__=="__main__":
    main()
