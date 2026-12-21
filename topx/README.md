# TopX 本地部署目录 (`topx/`)

- **源码：** `TopX-OOD-Code/`（https://github.com/CHDTevior/TopX-OOD-Code，commit `44d00199a7174747520786a0f418cb5a20d4aef5`，MIT License）
- **权重：** `models/topx.pt`（https://huggingface.co/Tevior/TopX-OOD ，CC BY-NC 4.0，请勿上传至 GitHub）
- **缓存：** `cache/xbot52/`
  - `xbot52_rig.npz`：X-Bot 52 骨架 TopX 规范定义（`+Y up, +Z forward, +X left`，保留原始 T-pose Rest Pose）
  - `xbot52_joint_sem.npy`：52/52 精确解剖对应的官方预计算 LLM2Vec 关节语义向量
  - `xbot52_joint_sem_sources.json`：每个关节语义向量的精确来源审计
  - `zero_text_emb.npy`：无文本提示条件下的全零向量（`cfg_text=1.0`）
- **独立环境：** Conda `topx`（Python 3.10.22，`torch==2.8.0+cu128`，未修改现有 `unimate` / `s1bbox` / `s2motion`）
- **一键运行官方 Demo：** `bash topx/scripts/run_demos.sh`
- **完整审计与实验报告：** `experiments/Box2TopX/20261221-box2topx-r01/`
