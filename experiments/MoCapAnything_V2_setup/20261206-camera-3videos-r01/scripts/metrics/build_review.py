"""Build CPU-only MAV2 R01 review artifacts from archived outputs."""
import argparse
import csv
from contextlib import ExitStack
from datetime import datetime
from itertools import zip_longest
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[2]
DB = REPO / 'dancingbox/results_5090/camera_tests'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 30
W, H, LABEL = 640, 480, 36
TILE = (W, H + LABEL)
LABELS = ('Normalized source', 'DancingBox comparison', 'MAV2 skeleton / camera', 'MAV2 character')
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 19)
COUNTS = (371, 411, 362)
WEIGHT = REPO / 'MoCapAnything_V2/checkpoints/video2pos2rot_epoch60.pt'
EXPECTED_SHA = 'f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    import hashlib
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def clip(number):
    vid = f'video{number:02d}'
    suffix = vid[-2:]
    raw = EXP / f'outputs/mav2_raw_{vid}/videos_{vid}/Mannequin22#{vid}'
    db = DB / f'video_{suffix}'
    mapping_path = EXP / f'inputs/frame_mapping/{suffix}_mapping.json'
    mapping = read_json(mapping_path)
    source = EXP / 'inputs/normalized' / Path(mapping['normalized']).name
    compare = EXP / f'outputs/compare/{vid}/compare.json'
    character = EXP / f'outputs/blender/{vid}/{vid}_character.mp4'
    db_video = db / f'comparison/comparison_video_{suffix}.mp4'
    prefix = raw / 'Mannequin22_Mannequin22'
    paths = [source, db_video, Path(f'{prefix}_pose_compare_camera.mp4'), character]
    return vid, paths, prefix, db, mapping, compare


def report_metrics(vid, prefix, diagnostic, expected, rendered, run=EXP):
    raw = np.load(f'{prefix}_pose_pred.npy', allow_pickle=False)
    rot = np.load(f'{prefix}_rot6d_pred.npy', allow_pickle=False)
    names = diagnostic['mav2']['joint_order']
    bvh = Path(f'{prefix}_rot6d_pred.bvh').read_text()
    hierarchy, motion = bvh.split('MOTION', 1)
    edges = {}
    last = None
    stack = []
    for line in hierarchy.splitlines():
        line = line.strip()
        if line.startswith(('ROOT ', 'JOINT ')):
            last = line.split()[1]
            edges[last] = stack[-1] if stack else None
        elif line == 'End Site':
            last = None
        elif line == '{':
            stack.append(last)
        elif line == '}':
            stack.pop()
    bvh_count = int(re.search(r'Frames:\s*(\d+)', motion)[1])
    bvh_rows = len(motion.strip().splitlines()) - 2
    assert list(edges) == names and len(names) == 22
    assert raw.ndim == 3 and raw.shape[1] >= 22 and raw.shape[2] == 3
    assert len(raw) == len(rot) == bvh_count == bvh_rows == expected
    pose = raw[:, :22].astype(np.float64)
    xyz = np.where(np.isfinite(pose), pose, np.nan)
    derivatives = {
        key: np.linalg.norm(np.diff(xyz, n=order, axis=0), axis=2) * FPS ** order
        for order, key in enumerate(('speed_p95', 'accel_p95', 'jerk_p95'), start=1)
    }

    def p95(values):
        valid = values[np.isfinite(values)]
        return float(np.percentile(valid, 95)) if valid.size else None

    joints = []
    variances = []
    for index, (name, parent) in enumerate(edges.items()):
        lengths = (np.linalg.norm(xyz[:, index] - xyz[:, names.index(parent)], axis=1)
                   if parent else np.array([]))
        lengths = lengths[np.isfinite(lengths)]
        variance = float(lengths.var()) if lengths.size else None
        if variance is not None:
            variances.append(variance)
        joints.append(dict(video=vid, joint_index_0based=index, joint=name, parent=parent,
                           valid_frames=int(np.isfinite(xyz[:, index]).all(axis=1).sum()),
                           nan_count=int(np.isnan(pose[:, index]).sum()),
                           inf_count=int(np.isinf(pose[:, index]).sum()),
                           bone_valid_frames=len(lengths),
                           bone_len_mean=float(lengths.mean()) if lengths.size else None,
                           bone_len_var=variance,
                           **{key: p95(values[:, index]) for key, values in derivatives.items()}))
    root = np.linalg.norm(xyz[:, 0] - xyz[0, 0], axis=1)
    valid_root = root[np.isfinite(root)]
    log = (run / f'logs/{vid}/infer.log').read_text()
    begin = re.findall(r'^FULL_\S+_START (.+) CST (\d{4})$', log, re.M)
    end = re.findall(r'^FULL_\S+_END (.+) CST (\d{4}) EXIT=(\d+)$', log, re.M)
    assert len(begin) == len(end) == 1 and end[0][2] == '0'
    assert re.findall(r'(\d+) frames -> 推理', log) == [str(expected)]
    times = [datetime.strptime(f'{day} {year}', '%a %b %d %H:%M:%S %Y')
             .replace(tzinfo=ZoneInfo('Asia/Shanghai')) for day, year, *_ in (begin[0], end[0])]
    samples = run / f'logs/{vid}/resource_samples.txt'
    peak = (max(int(line.split()[1]) for line in samples.read_text().splitlines() if line.strip())
            if samples.is_file() else '未采样')
    metrics = dict(video=vid, frame_coverage=f'{len(raw)}/{expected}', joint_count=len(names),
                   nan_count=int(np.isnan(pose).sum()), inf_count=int(np.isinf(pose).sum()),
                   bone_len_var_mean=float(np.mean(variances)) if variances else None,
                   bone_len_var_max=max(variances, default=None),
                   **{key: p95(values) for key, values in derivatives.items()},
                   root_drift_max=float(valid_root.max()) if valid_root.size else None,
                   root_drift_end=float(root[-1]) if np.isfinite(root[-1]) else None,
                   inference_wall_time_s=int((times[1] - times[0]).total_seconds()),
                   peak_vram_sampled_mib=peak, character_render_frames=rendered)
    return xyz, names, metrics, joints


def select_frames(pose, names, diagnostic, db):
    vectors = np.stack([
        pose[:, names.index(f'{tip}_{side}')] - pose[:, names.index(f'{anchor}_{side}')]
        for side in ('L', 'R') for tip, anchor in (('Wrist', 'Shoulder'), ('Ankle', 'Hip'))
    ], axis=1)
    amplitude = np.sqrt(np.mean(np.sum((vectors - vectors[0]) ** 2, axis=2), axis=1))
    if not np.isfinite(amplitude).all():
        raise ValueError('Nonfinite limb-amplitude sample')
    smooth = np.convolve(np.pad(amplitude, (4, 4), mode='edge'), np.ones(9) / 9, mode='valid')
    selected = {}

    def add(index, reason):
        selected.setdefault(int(index), []).append(reason)

    peak = int(np.argmax(smooth))
    add(0, '起始帧')
    add(len(pose) - 1, '结束帧')
    add(peak, '四肢幅度平滑曲线全局峰值')
    falling = np.flatnonzero(smooth[peak + 1:] <= 0.75 * smooth[peak])
    if falling.size:
        add(peak + 1 + falling[0], '回落：主峰后首次降至峰值的 75% 或以下')
    else:
        drawdown = np.maximum.accumulate(smooth) - smooth
        trough = int(np.argmax(drawdown))
        add(np.argmax(smooth[:trough + 1]), '次峰：全片最大峰谷降幅的起点')
        add(trough, '回落：全片最大峰谷降幅的终点，主峰位于片尾附近')
    for window in np.array_split(np.arange(1, len(pose) - 1), 8):
        add(window[np.argmax(smooth[window])], '全片八个连续区间之一的幅度最高点')
    slopes = np.abs(np.diff(smooth, prepend=smooth[0]))
    for window in np.array_split(np.arange(1, len(pose) - 1), 4):
        add(window[np.argmax(slopes[window])], '全片四个连续区间之一的幅度变化最快点')

    evidence = diagnostic['dancingbox']['recomputed_bbox_within_overlap']['parts']
    frames = np.array(diagnostic['timeline']['shared_original_frames_0based'])
    bbox = np.load(db / 'mocap/bboxs.npy', allow_pickle=False)
    zeros = (bbox == 0).reshape(len(frames), bbox.shape[1], -1).all(axis=2).sum(axis=1)
    if np.any(zeros):
        candidates = frames[zeros == zeros.max()]
        add(candidates[np.argmax(smooth[candidates])],
            f'遮挡或跟踪失效候选：DancingBox 同帧最多 {zeros.max()} 个部件框置零，取其中四肢幅度最大帧')
    jump = max(evidence.values(), key=lambda part: part['center_step']['max'])
    add(jump['max_step_original_frame_0based'],
        '遮挡或跟踪失效候选：现有 DancingBox 诊断的最大部件框中心跳变到达帧')

    # Reviewed source-image examples supplement the automated diagnostic candidates.
    visual = read_json(EXP / 'scripts/metrics/visibility_review.json')
    for frame, reason in visual.get(db.name, {}).items():
        add(int(frame), reason)
    assert len(selected) >= 10
    return [dict(frame_0based=i, time_seconds=i / FPS, reasons=selected[i],
                 limb_amplitude_native=float(amplitude[i]), smoothed_amplitude_native=float(smooth[i]))
            for i in sorted(selected)]


def decode(path, stack, tag, limit=None):
    filt = (f'scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2,'
            f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x15181d,setsar=1,showinfo=checksum=0')
    command = [FFMPEG, '-hide_banner', '-loglevel', 'info', '-nostdin', '-xerror',
               '-noautorotate', '-threads', '3', '-i', str(path), '-map', '0:v:0',
               '-an', '-sn', '-dn', '-filter_threads', '1', '-vf', filt, '-fps_mode', 'passthrough']
    if limit:
        command += ['-frames:v', str(limit)]
    log = stack.enter_context((EXP / f'logs/codex/metrics_decode_{tag}.log').open('w+'))
    print('DECODE', json.dumps(command), flush=True)
    proc = stack.enter_context(subprocess.Popen(command + ['-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'],
                                                stdout=subprocess.PIPE, stderr=log))
    while frame := proc.stdout.read(W * H * 3):
        if len(frame) != W * H * 3:
            raise ValueError(f'Incomplete RGB frame in {path}')
        yield Image.frombytes('RGB', (W, H), frame)
    if proc.wait():
        raise ValueError(f'FFmpeg decode failed: {path}')
    log.seek(0)
    source_stream = next(line for line in log if 'Stream #' in line and 'Video:' in line)
    pts = [float(value) for line in log
           for value in re.findall(r'\bpts_time:\s*([0-9.eE+-]+)', line)
           if 'Parsed_showinfo' in line]
    if not pts or not np.allclose(np.array(pts) - pts[0], np.arange(len(pts)) / FPS,
                                  rtol=0, atol=0.0001):
        raise ValueError(f'Expected uniform frame timestamps in {path}')
    if not re.search(r'\b30(?:\.0+)? fps\b', source_stream):
        raise ValueError(f'Expected 30 fps in {path}: {source_stream}')


def compose(vid, paths, selections, expected, smoke=False):
    out = EXP / 'comparisons' / vid
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
    ws, hs = TILE
    target = EXP / 'logs/codex/upright_metrics_smoke.mp4' if smoke else out / 'timeline_4way.mp4'
    picked = {frame['frame_0based']: frame for frame in selections}
    cells = []
    counts = [0] * len(paths)
    limit = 12 if smoke else None
    with ExitStack() as stack:
        writer = imageio_ffmpeg.write_frames(str(target), (ws * 2, hs * 2), fps=FPS, codec='libx264',
                                             macro_block_size=1, ffmpeg_log_level='warning',
                                             output_params=['-preset', 'fast', '-crf', '18', '-threads', '4',
                                                            '-movflags', '+faststart'])
        next(writer)
        stack.callback(writer.close)
        tag = f'upright_{vid}_smoke' if smoke else f'upright_{vid}'
        streams = [decode(path, stack, f'{tag}_{slot}', limit) for slot, path in enumerate(paths)]
        for index, frames in enumerate(zip_longest(*streams)):
            canvas = Image.new('RGB', (ws * 2, hs * 2), '#15181d')
            draw = ImageDraw.Draw(canvas)
            for slot, image in enumerate(frames):
                x, y = slot % 2 * ws, slot // 2 * hs
                name = LABELS[slot]
                if image is None:
                    name += ' / MISSING FRAME'
                else:
                    counts[slot] += 1
                    canvas.paste(image, (x, y + LABEL))
                draw.text((x + 10, y + 7), name, font=FONT, fill='#f2f4f8')
            draw.text((ws - 87, 7), f'{index:04d}', font=FONT, fill='#bdc8d6')
            writer.send(canvas.tobytes())
            if not smoke and index in picked:
                row = Image.new('RGB', (ws * 4, hs), '#15181d')
                for slot in range(4):
                    x, y = slot % 2 * ws, slot // 2 * hs
                    row.paste(canvas.crop((x, y, x + ws, y + hs)), (slot * ws, 0))
                cells.append((index, row))
    decoded, duration = imageio_ffmpeg.count_frames_and_secs(str(target))
    assert counts == [limit or expected] * len(paths) and decoded == (limit or expected)
    assert abs(duration - decoded / FPS) <= 0.02
    print(vid, 'decoded input counts', counts, 'output', decoded, flush=True)
    if smoke:
        return
    assert len(cells) == len(selections)
    contact = Image.new('RGB', (ws * 4, (hs + LABEL) * len(cells)), '#252c36')
    draw = ImageDraw.Draw(contact)
    for row_index, (index, row) in enumerate(cells):
        y = row_index * (hs + LABEL)
        draw.text((10, y + 7), f'{vid}  /  frame {index:04d}  /  {index/FPS:.3f} s',
                  font=FONT, fill='#f2f4f8')
        contact.paste(row, (0, y + LABEL))
    contact.save(out / 'keyframes_contact.png')
    write_json(out / 'keyframes.json', dict(video=vid, fps=FPS, frame_index_base=0,
                                           amplitude_definition='RMS change from frame 0 of wrist-minus-shoulder and ankle-minus-hip vectors, both sides; centered 9-frame mean, edge replication.',
                                           frames=selections))
    return counts, decoded


def index_artifacts():
    actual = digest(WEIGHT)
    if actual != EXPECTED_SHA:
        raise ValueError(f'Checkpoint checksum mismatch: {actual}')
    paths = set()
    for pattern in ('config/*.yaml', 'patches/*.diff',
                    'inputs/input_manifest.csv', 'inputs/frame_mapping/*.json',
                    'scripts/blender/*.*', 'scripts/compare/*.*', 'scripts/metrics/*.*',
                    'outputs/compare/SUMMARY.md', 'outputs/compare/smoke/*.*',
                    'outputs/blender_smoke_test/*.*', 'metrics/*.*',
                    'comparisons/README.md', 'comparisons/video*/*.*', 'logs/blender/*.log',
                    'logs/codex/rerun_upright_NOTES.md', 'logs/codex/upright_*.log',
                    'logs/codex/upright_*_qa.png', 'logs/codex/metrics_decode_upright_*.log',
                    'logs/codex/upright_metrics_smoke.mp4', 'logs/codex/upright_verification.jsonl',
                    'logs/codex/verify_deliverables.py', 'logs/pipeline_upright.log',
                    'logs/smoke/verification*.json'):
        paths.update(EXP.glob(pattern))
    paths.update(EXP.glob('outputs/mav2_raw_smoke/videos_smoke/*/Mannequin22_*'))
    for number in range(1, 4):
        vid, media, prefix, db, _, compare = clip(number)
        paths.update(media)
        paths.update(prefix.parent.glob(f'{prefix.name}_*'))
        paths.update(media[-1].parent.glob('*.*'))
        paths.update(compare.parent.glob('*.*'))
        paths.update((EXP / 'logs' / vid).glob('*.log'))
        paths.update((EXP / 'logs' / vid).glob('vram_*.txt'))
        paths.add(EXP / 'logs' / vid / 'resource_samples.txt')
        paths.add(EXP / 'logs' / vid / 'verification.json')
        paths.update(db / name for name in ('comparison/' + media[1].stem + '.filter.txt',
                                            'input/frame_mapping.csv', 'input/metadata.json',
                                            'mocap/bboxs.npy', 'mocap/diagnostics.json',
                                            'mocap/mocap_frame_mapping.csv'))
    paths.add(DB / 'CAMERA_TEST_REPORT.md')
    paths.add(DB / 'validation.json')
    paths.add(EXP / 'preprocessing/work/zoo/species_info_dict.npy')
    paths.add(EXP / 'rig/processed/Mannequin22/Mannequin22.fbx')
    paths.add(EXP / 'rig/original/Box2Unimate_A_dense_seed42.fbx')
    files = [dict(path=str(path.relative_to(EXP) if path.is_relative_to(EXP) else path.resolve()),
                  bytes=path.stat().st_size, sha256=digest(path)) for path in sorted(paths)]
    write_json(EXP / 'manifest.json', dict(
        run_id='20261206-MAV2-Camera-3Videos-R01', title='MoCapAnything V2 三视频统一时间轴对照',
        status='运行完成', acceptance='交付文件核验通过，动作质量待人工验收',
        research_conclusion='wild RGB 无关节真值，现有数据仅支持覆盖率和诊断评价。',
        date='2026-12-07', timezone='Asia/Shanghai', fps=FPS,
        execution=dict(code_revision='c99fb22c2f6001958c73c197065322b98ca0b93b', attempt='upright'),
        archived_attempts=[dict(path='archive/attemptA_inverted_input_20261207/',
                                status='作废，仅作对照', reason='标准化输入编码像素倒立')],
        normalized_input_provenance='inputs/input_manifest.csv',
        frame_mapping_note='Only source identity and frame mapping are reused from inputs/frame_mapping. Its normalization metadata and inputs/input_manifest.json refer to Attempt A.',
        summary='三段四路 30 fps 全帧对照、诊断指标及文件校验；动作质量待人工验收。',
        review_git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        primary_preview='comparisons/video01/timeline_4way.mp4',
        weights=[dict(path=str(WEIGHT), sha256=actual)], files=files))
    checksum_rows = [f"{item['sha256']}  {item['path']}" for item in files]
    checksum_rows.append(f"{digest(EXP / 'manifest.json')}  manifest.json")
    (EXP / 'MANIFEST_SHA256.txt').write_text('\n'.join(checksum_rows) + '\n', encoding='utf-8')
    print('Manifest files:', len(files), flush=True)


def build(smoke):
    summaries, all_joints, timelines = [], [], []
    with (EXP / 'inputs/input_manifest.csv').open(newline='') as stream:
        inputs = {row['id']: row for row in csv.DictReader(stream)}
    for number, expected in enumerate(COUNTS, 1):
        vid, media, prefix, db, mapping, compare = clip(number)
        diagnostic = read_json(compare)
        assert diagnostic['timeline']['aligned'] and diagnostic['timeline']['source_sha256_matches']
        assert mapping['frame_mapping'] == '1:1 source_frame_i -> normalized_frame_i'
        source = inputs[vid[-2:]]
        assert source['src_sha256'] == mapping['src_sha256']
        assert Path(source['normalized']) == media[0]
        assert int(source['decoded_frames']) == int(source['expected_frames']) == expected
        assert source['pixel_hxw'] == '1920x1080'
        assert float(source['orientation_meta']) == 0 and digest(media[0]) == source['norm_sha256']
        with (db / 'input/frame_mapping.csv').open(newline='') as stream:
            pairs = [(int(row['processed_frame']), int(row['original_frame'])) for row in csv.DictReader(stream)]
        assert pairs == [(i, i) for i in range(expected)]
        render_report = read_json(media[-1].parent / 'report.json')
        assert render_report['fps'] == FPS
        pose, names, summary, joints = report_metrics(vid, prefix, diagnostic, expected, render_report['frames'])
        selections = select_frames(pose, names, diagnostic, db)
        result = compose(vid, media, selections, expected, smoke)
        if smoke:
            return
        counts, decoded = result
        assert counts[3] == render_report['frames'] == expected
        summary['character_render_frames'] = counts[3]
        summaries.append(summary)
        all_joints.extend(joints)
        timelines.append(dict(video=vid, input_frames=dict(zip(LABELS, counts)),
                              output_frames=decoded, fps=FPS,
                              dancingbox_mocap_fps=diagnostic['timeline']['dancingbox_mocap_fps']))
    write_csv(EXP / 'metrics/metrics.csv', summaries)
    write_csv(EXP / 'metrics/joint_metrics.csv', all_joints)
    write_json(EXP / 'metrics/timeline_verification.json', timelines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['smoke', 'build', 'manifest'])
    args = parser.parse_args()
    if args.stage == 'manifest':
        index_artifacts()
    else:
        build(args.stage == 'smoke')
