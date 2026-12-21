# 实验任务书登记：`20261221-box2topx-r01`

- **实验编号：** `20261221-box2topx-r01`
- **目标：** 在本地部署 TopX（`TopX-OOD-Code` + `topx.pt`），审计 `KTJD-17` 接口，建立 `Box2TopX` 最小可验证适配层，并在统一 X-Bot 52 骨架与零泄露协议下对比 `B1` SLERP、`B2` PCHIP、`U1/U2` UniMate、`T1` TopX 原生与 `T2/T3/T4` 自定义条件生成，以及 `120 / 180 / 240` 帧长序列对比。
- **官方资源：**
  - 论文：https://arxiv.org/abs/2610.34321
  - 源码：https://github.com/CHDTevior/TopX-OOD-Code（commit `44d00199a7174747520786a0f418cb5a20d4aef5`，MIT）
  - 权重：https://huggingface.co/Tevior/TopX-OOD （`topx.pt`，CC BY-NC 4.0，293,162,895 bytes，SHA256 `f6d8e086235d1f99069cce47a2a7e5d59141a9442b7b5b2880937716b0ee405a`）
  - Demo 骨架来源：Sketchfab / UniML3D（CC BY 4.0 / ODC-BY 1.0）
- **产物目录：** `experiments/Box2TopX/20261221-box2topx-r01/`
- **隔离约束：** 独立 `topx` Conda 环境；不修改现有 `unimate`/`s1bbox`/`s2motion` 环境；不向 GitHub 上传模型权重与大缓存；实验完成前不替换主干 UniMate。
