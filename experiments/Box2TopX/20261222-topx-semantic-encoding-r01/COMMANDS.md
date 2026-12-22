# 完整复现命令 (`COMMANDS.md`)

> 实验编号：`20261222-topx-semantic-encoding-r01`
> 工作区：`D:\Projects\SSH\ican`（WSL2 `Ubuntu-22.04`: `/mnt/d/Projects/SSH/ican`）

---

## 1. 环境准备（一次性，隔离 `llm2vec` 环境，不修改 `topx` / `unimate`）

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/bootstrap_llm2vec_env.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/llm2vec/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/verify_llm2vec_env.py"
```

## 2. 下载公开 `LLM2Vec-Mistral-7B` 组件（无需门禁 Token）

- `LLM2Vec-Mistral-7B-Instruct-v2-mntp` 与 `-supervised` 适配器（各 `83.9 MB`）下载至 `/home/felix/hf-cache/mistral_llm2vec/`。
- `Mistral-7B-Instruct-v0.2` 3 个 `.safetensors` 分片（`14.48 GB`，SHA256 与官方 Hugging Face LFS 逐位一致）下载至 `D:\Projects\SSH\ican\topx\models\Mistral-7B-Instruct-v0.2\`。

## 3. 低内存精确合并 LoRA 权重（`base + MNTP + supervised`）

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/llm2vec/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/merge_mistral_lora.py --base_dir /mnt/d/Projects/SSH/ican/topx/models/Mistral-7B-Instruct-v0.2 --mntp_dir /home/felix/hf-cache/mistral_llm2vec/LLM2Vec-Mistral-7B-Instruct-v2-mntp --sup_dir /home/felix/hf-cache/mistral_llm2vec/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised --out_dir /home/felix/hf-cache/mistral_llm2vec/merged_llm2vec_mistral --orig_base_id mistralai/Mistral-7B-Instruct-v0.2"
```

## 4. 离线构建骨架与编码任务清单

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/build_nonhumanoid_rigs.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/build_encode_jobs.py"
```

## 5. 执行 `LLM2Vec-Mistral-7B` 离线编码

```bash
# 4-bit NF4 GPU 主力编码（38 条文本 + 7 套骨架）
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/llm2vec/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/encode_llm2vec.py --backbone mistral --mode nf4_gpu --merged_dir /home/felix/hf-cache/mistral_llm2vec/merged_llm2vec_mistral --job /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/encode_jobs/full_job.json --out_dir /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/embeddings/nf4_gpu"

# 非量化 bf16_cpu 参考样本编码
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/llm2vec/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/encode_llm2vec.py --backbone mistral --mode bf16_cpu --merged_dir /home/felix/hf-cache/mistral_llm2vec/merged_llm2vec_mistral --job /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/encode_jobs/bf16_ref_sample_job.json --out_dir /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/embeddings/bf16_cpu"
```

## 6. 官方 Demo 向量核验与跨空间几何诊断

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/verify_demo_embeddings.py --modes nf4_gpu"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/check_linear_alignability.py"
```

## 7. 原生文本驱动、四组语义消融、非人形骨架与 Box2TopX 补全复测

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/run_native_text_and_ablation.py --emb_mode nf4_gpu"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/run_nonhumanoid_tests.py --emb_mode nf4_gpu"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/run_box2topx_semantic_retest.py --emb_mode nf4_gpu"
```

## 8. 图表、同步对比视频、Blender 导出与资产清单

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/plot_semantic_results.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/s1bbox/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/render_semantic_videos.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/run_semantic_blender_exports.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-r01/scripts/build_manifest.py"
```
