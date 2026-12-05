# 20261205-demo-5060-r02 运行命令与复现步骤

```bash
# 1. 批量运行官方 Zoo 5 条样例
bash scripts/run_batch.sh

# 2. 校验 5 条样例的数组、BVH 与视频解码
python scripts/verify_run.py
```

> 复现注意：Windows Blender 网格导入路径分隔符问题已在 `20261205-full-setup-5060-r03` 通过临时渲染脚本包装解决。
