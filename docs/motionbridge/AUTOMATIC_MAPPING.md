# 从实体部件到目标骨骼边

v0.2 支持同形态人形手臂和腿、鸟翼、四足前后肢。只在标定时解一次。每个动作帧继续使用已有的 v0.1 方向求解和生成后端。运行时只需要本地 Python、NumPy 和 SciPy，YAML 配置另需 PyYAML。

## 五步运行一个没有外部资产的例子

在仓库根目录执行以下 PowerShell 命令，输出选新目录。示例构造一副带肩部支撑的数字双翼和独立的代理。第一次执行会生成可读的注册、骨架和配置文件。
```powershell
$env:PYTHONPATH = "."
$D = "runs/bridge-demo-01"
python experiments/motionbridge/20270101-motionbridge-v02-automatic-mapper-r01/scripts/demo.py $D
python -m motionbridge.cli map --config "$D/config.json" --out "$D/map"
python -m motionbridge.cli prepare --config "$D/config.json" --out "$D/prep"
python -m motionbridge.cli generate --backend deterministic --condition "$D/prep/condition" --out "$D/result"
python -m motionbridge.cli verify --run "$D/result"
```

先打开 `map/mapping.svg`，按颜色核对两侧链。灰色边没有对应的方向约束。`mapping_audit.json` 给出身体坐标下的部件、原始关节 ID、符号、未约束边、哈希和问题列表。`candidates.json` 保存所有链对及拒绝依据。`mapping.json` 只在允许执行时产生。再次使用同一映射时，在原来的 mapping 对象里增加 `cache: runs/bridge-demo-01/map/mapping.json`。缓存、候选和审计应放在一起。更换动作只改 input。更换代理、标定、骨架、模板、策略或算法版本会触发 STALE_CACHE，此时去掉 cache 重新运行 map。不要用旧成功目录继续做失败后的 generate。

## 代码入口

```python
from motionbridge.mapping import AutomaticMapper

proposal = AutomaticMapper().propose(proxy, skeleton, {
    "registration": registration_dict,
    "use_names": False, "allow_partial": False, "fixed_body": False,
})
print(proposal.audit["status"], proposal.audit["issues"])
mapping = proposal.accepted()  # 不允许执行时抛出带 code 的 ValidationError
```

`resolve` 与上面直接调用 accepted 等价。保留旧的 `mapping: manual.json` 路径和 ConfiguredMapper。后者也可以独立读回自动生成的标准 MappingSpec。CLI 复用自动输出时要求保留注册和审计，以便检查内容是否发生变化。inspect 的 FILES_PRESENT 只表示所配置文件存在，模型环境、语义维数和推理是否成功需要单独验证。

## 为什么分两次匹配

1. 物理侧的一个节点是一段带主轴的部件。先按真实连接从 body_anchor 向外遍历，依次取得各链的部件。关节树的一对父子节点才对应一段目标骨骼。用 rest FK 回算位置，检查局部旋转、偏移和世界位置一致。
2. 身体坐标的横轴是解剖左侧。目标端沿中央关节树找向外延伸的路径。人形按附件高度分组，四足按附件前后分组，鸟翼检查横向延伸。短侧向支撑、末端细节及羽毛分叉依据方向、邻接和相对长度处理。保留原始边和裁剪说明，深度超过 12 或路径多于 64 时拒绝。该规则依赖可信的身体基准、接近中央的根和可分辨的附件。收拢翼、极不对称或只有一层附件的目标可能失败。
3. 排除角色、侧别和前后冲突。对每对剩余候选，用动态规划按顺序配对或跳过。边代价是顺序偏差 × 0.46、相对长度差 × 0.30、方向差 × 0.24 的和，跳过一段的代价是 0.36。排除各已选边重新求解，最小差距低于 0.05 时拒绝。只接收连续的近端前缀。2 对 3 可保留两条直接边，3 对 2 可留空远端，非零中间段需要跨过时拒绝。
4. 链代价采用拓扑、附件、方向、相对长度和功能角色，权重依次为 2、1、2、2、1。可选名称词典权重 0.5，缺失时重新归一。源和目标的名字都可用时检查名称侧别冲突。每条源链有独立的留空选项，默认代价 0.54。用 Hungarian 全局分配，禁用选中的链对后再求一次全局最优。总代价差小于 0.055、链代价超过 0.44 或单边代价超过 0.46 均不自动确认。分数仅用于排序与拒绝。最终执行旧 validator，并额外检查连续性和父骨冲突。
5. 映射拒绝或部分未获允许时，map 和 prepare 返回 2。默认不锁根位置、派生位置或轴向扭转。方向可以由确定性后端的 Swing 初始化使用。TopX 用世界静止姿态差值旋转，不能直接锁一条方向。示例显式启用中性扭转近似、固定躯干和派生位置。模型仍可能产生位置漂移。遮挡、置信度和映射可靠性分别处理，未知速度默认不锁。

详细输入见 [注册说明](PROXY_REGISTRATION.md)。真实资产命令见 [本轮复现记录](../../experiments/motionbridge/20270101-motionbridge-v02-automatic-mapper-r01/COMMANDS.md)。
