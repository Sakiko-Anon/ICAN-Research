"""Recompute motion and orientation diagnostics from both attempts' raw predictions."""
from pathlib import Path

import numpy as np

from build_review import COUNTS, EXP, clip, read_json, report_metrics

ARCHIVE = EXP / 'archive/attemptA_inverted_input_20261207'


def orientation(prefix, pose, names):
    bvh = Path(f'{prefix}_rot6d_pred.bvh').read_text()
    hierarchy, motion = bvh.split('MOTION', 1)
    channels = next(line.split() for line in hierarchy.splitlines() if 'CHANNELS' in line)
    assert channels == ['CHANNELS', '6', 'Xposition', 'Yposition', 'Zposition',
                        'Zrotation', 'Yrotation', 'Xrotation']
    z, y, x = np.deg2rad(np.loadtxt(motion.strip().splitlines()[2:], usecols=(3, 4, 5))).T
    assert len(z) == len(pose) and np.isfinite([x, y, z]).all()
    up_y = np.cos(z) * np.cos(x) + np.sin(z) * np.sin(y) * np.sin(x)
    head_root_y = pose[-1, names.index('Head_M'), 1] - pose[-1, names.index('Root_M'), 1]
    return int((up_y < 0).sum()), float(up_y[-1]), float(head_root_y)


def main():
    lines = [
        '# Attempt A 与正立输入复跑对照', '',
        'Attempt A 的输入编码像素倒立，结果仅作为历史对照。两轮均读取原始 MAV2 预测，以相同脚本复算。',
        '速度、加速度、jerk 分别取 30 fps 一至三阶差分的向量模长，在所有有效帧和 22 个关节上取 P95。',
        '骨长方差为各父子关节边跨帧总体方差的均值和最大值，使用 pose 原生坐标的平方单位。', '',
        '| 视频 | 轮次 | Speed P95 | Accel P95 | Jerk P95 | 骨长方差均值 | 骨长方差最大 | 根向上 Y<0 帧数 | 末帧根向上 Y | 末帧头根 Y 差 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for index, expected in enumerate(COUNTS, 1):
        vid, _, prefix, _, _, compare = clip(index)
        diagnostic = read_json(compare)
        for label, run in [('Attempt A', ARCHIVE), ('正立输入', EXP)]:
            raw = run / prefix.relative_to(EXP)
            pose, names, metrics, _ = report_metrics(vid, raw, diagnostic, expected, None, run)
            count, end_up, end_gap = orientation(raw, pose, names)
            if run == ARCHIVE:
                assert count == (17, 46, 61)[index - 1]
            keys = ('speed_p95', 'accel_p95', 'jerk_p95', 'bone_len_var_mean', 'bone_len_var_max')
            values = ' | '.join(f'{metrics[key]:.8g}' for key in keys)
            lines.append(f'| {vid} | {label} | {values} | {count} | {end_up:.6f} | {end_gap:.6f} |')
    lines += [
        '', '根向上 Y 为 BVH 根旋转按 Z/Y/X 通道应用到休止态 +Y 后的 Y 分量。',
        '末帧头根 Y 差取原始 pose 的 Head_M 减 Root_M，单位为原生坐标。',
        '根向上 Y 为负表示根局部向上轴指向下半空间。wild 视频无真值，指标用于排查朝向与运动变化。', '',
    ]
    (EXP / 'metrics/attemptA_vs_upright.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
