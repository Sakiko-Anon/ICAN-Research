# 完整复现命令 (`COMMANDS.md`)

> 实验编号：`20261222-topx-semantic-encoding-llama3-r01`

## 1. 认证与权重准备

- 需用户提前获得 `meta-llama/Meta-Llama-3-8B-Instruct` 授权并配置本地 `~/.cache/huggingface/token`（验证 `HTTP 200`，绝不写入仓库或日志）。
- 4 个 `.safetensors` 分片（`16.06 GB`，SHA256 与官方 Hugging Face LFS 逐位一致）存至 `D:\Projects\SSH\ican\topx\models\Meta-Llama-3-8B-Instruct\`（已 `.gitignore`）。
- 两个 LoRA 适配器（`LLM2Vec-Meta-Llama-3-8B-Instruct-mntp` 与 `-supervised`，各 `161 MB`）存至 `/home/felix/hf-cache/llama3_llm2vec/`。

## 2. 分片合并、编码与官方 Demo 核验

```bash
wsl -d Ubuntu-22.04 -- bash -lc "set -e; /home/felix/miniconda3/envs/llm2vec/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/merge_lora_shards.py --base_dir /mnt/d/Projects/SSH/ican/topx/models/Meta-Llama-3-8B-Instruct --mntp_dir /home/felix/hf-cache/llama3_llm2vec/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp --sup_dir /home/felix/hf-cache/llama3_llm2vec/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised --out_dir /home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3 --orig_base_id meta-llama/Meta-Llama-3-8B-Instruct; /home/felix/miniconda3/envs/llm2vec/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_llm2vec.py --backbone llama3 --mode nf4_gpu --merged_dir /home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3 --job /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_jobs/full_job.json --out_dir /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/embeddings/nf4_gpu; /home/felix/miniconda3/envs/topx/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/verify_demo_embeddings.py --modes nf4_gpu"
```

## 3. 全量对照实验

```bash
wsl -d Ubuntu-22.04 -- bash -lc "set -e; /home/felix/miniconda3/envs/topx/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/run_native_text_and_ablation.py --emb_mode nf4_gpu; /home/felix/miniconda3/envs/topx/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/run_nonhumanoid_tests.py --emb_mode nf4_gpu"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/run_box2topx_semantic_retest.py --emb_mode nf4_gpu"
```

## 4. `bf16_cpu` 非量化参考核验、图表、视频、Blender 导出与清单

```bash
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/llm2vec/bin/python -u /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_llm2vec.py --backbone llama3 --mode bf16_cpu --merged_dir /home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3 --job /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_jobs/bf16_3cap_check.json --out_dir /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/embeddings/bf16_cpu"
wsl -d Ubuntu-22.04 -- bash -lc "set -e; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/plot_semantic_results.py; /home/felix/miniconda3/envs/s1bbox/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/render_semantic_videos.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/run_semantic_blender_exports.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/topx/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/build_manifest.py"
```
