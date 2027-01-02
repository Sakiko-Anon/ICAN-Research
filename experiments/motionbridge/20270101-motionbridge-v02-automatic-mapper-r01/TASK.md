# ICAN 工程研发任务书：MotionBridge v0.2

**日期：** 2027-01-01  
**建议实验 ID：** `20270101-motionbridge-v02-automatic-mapper-r01`  
**任务性质：** 自动功能骨骼映射、通用运动链匹配、非人形代理驱动验证  
**目标仓库：** https://github.com/Sakiko-Anon/ICAN-Research  
**当前仓库基线：** `323b79a57ee287d12c3b5ecfc56d35c3641358b3`（v0.1 功能提交 `b0146672dbc3aad24da3ecdce51e8c7829eecc4a`）；执行时重查本地 HEAD、分支及工作区。  
**前置任务：** `20261226-motionbridge-v01-r01`。  
**核心交付：** `AutomaticMapper`、代理注册与功能骨架表示、可审计自动映射配置、映射评价基准、真实非人形骨架端到端示例。

---

## 1. 任务背景

MotionBridge v0.1 已经建立公共运动表示与运动学管线，实现 DancingBox 分段 BBox、稀疏姿态与 MoCapAnything V2 观测读取，统一构建 MotionCondition / MotionInitialPose，并接入 Deterministic、UniMate、TopX。历史验收报告显示 CPU 测试 20/20、历史确定性回归 9/9、三后端单窗实跑及导出均通过。上述结果是工程验收，不是独立 MoCap 精度或非人形生成泛化证明。

目前最大的瓶颈是 `ConfiguredMapper`。它要求开发者手工写出每个源部件和目标骨骼边的对应关系。例如：

- 木偶上臂 → X-Bot 的肩至肘；
- 鸟类实体近端翼部 → Bird Rig 的近端翼骨；
- 四足动物前腿 → Sheep 或 Go2 的相应前肢运动链。

虽然 v0.1 已消除核心算法对固定关节编号的依赖，但映射仍由开发者预先给定。不同代理、不同骨架需要重新制作 MappingSpec。因此，v0.2 应解决的问题是：**在有限、明确的结构先验与一次性代理注册条件下，自动发现相应功能的运动链，自动生成可供现有 MotionBridge 使用的映射。**

项目目标是结构相近的实体代理驱动相应角色，并不是任意人形动作迁移到任意鸟类、四足或机械角色，也不是仅凭一个未知物体的 BBox 就识别完整身体结构。

## 2. 本轮目标与完成定义

### 2.1 最终使用方式

新组员提供：

1. 一份已追踪的代理观测（MotionObservation），部件具有稳定 ID；
2. 一份代理注册描述：基本形态类别、已知物理连接关系、标定姿态与必要的身体基准；
3. 目标骨架（SkeletonSpec）及资产；
4. 通用映射策略（类别模板、阈值和运动学策略，而非该代理与该 rig 的逐部件配对表）。

系统一次性自动解析两侧结构、匹配运动链、校验对应边及方向、生成 MappingSpec；随后直接调用 v0.1 的条件构建、初值、模型适配与导出模块，生成动画。对同一版本代理和目标骨架，可缓存映射，后续新动作重用，不逐帧重新匹配。

### 2.2 本轮必须完成

- P0：通用代理注册协议与功能骨架表示，明确源“部件图”和目标“关节树”的区别。
- P0：人形、鸟类、四足三类的功能链候选提取与自动匹配；支持名称辅助和匿名（无名称）模式。
- P0：拓扑、几何、可选语义联合评分，链级全局一对一分配、链内有序匹配、方向符号与标定变换解析。
- P0：识别左右/前后模糊、缺失拓扑、冲突与不能支持的链；拒绝低可靠性对应。输出可审查的候选、解释和拒绝理由。
- P0：输出符合现有 MappingSpec 的直接骨段映射；不改坏既有 ConfiguredMapper 或旧配置。
- P0：冻结映射真值与测试集，独立评价匹配准确率、召回率、拒绝能力、时空不变性和执行成本。
- P1：使用真实模型资产 Bird Rig/鹰（优先）、Sheep/Go2，完成自动映射的验证；至少鸟类真实 rig 的确定性与 TopX 生成、导出闭环，缺少实拍时须使用明确标注的数字代理数据并单独记录真实物理代理阻塞。
- P1：验证已有真实人形代理视频可以替换手动映射，接入原三后端接口。两个生成模型无需重新做大规模对照。
- P1（有实体代理和拍摄条件时）：鸟类固定躯干、左右翼局部动作的真实视频 → MoCap → 自动映射 → 生成 → 导出。若无法取得代理，不能伪造实拍，标明 PARTIAL/BLOCKED 并提出补拍清单。

### 2.3 暂不做

- 不把 SAM2 自动首帧分割/AprilTag 检测、未知物体拓扑恢复和多机位 MoCap 精度改进混入本轮算法核心。MoCap 组可并行推进。
- 不训练新的骨架编码器、GNN、LLM 或动作生成模型；不切换 TopX 的 Llama-3 LLM2Vec。
- 不使用在线 Agent/LLM 对每个部件或每帧做配对。可选的离线名字词典/语义提示只能作为辅助。
- 不强行处理不同形态之间的动作语义迁移、所有非对称怪物、未知拓扑、循环机构。
- 不在本轮重写 UniMate/TopX 采样器、解决长动作拼接、接触动力学、软约束去噪。
- 不声称仅通过轴向方向可恢复完整 twist，也不将未知根运动变成可靠观测。
- v0.2 的强制匹配范围为“一源部件 → 一条真实目标骨段边”。链长度不等时允许有依据的部分匹配与留空，不强行分配全部骨骼。任意一对多/多对一运动约束优化不是本轮必做。

## 3. 代码基线与开发规范

先阅读：

- `AGENTS.md`、`README.md`、`experiments/RUN_TEMPLATE.md`、`experiments/README.md`；
- `docs/motionbridge/README.md`、`DATA_CONTRACT.md`、`ADAPTER_CONTRACT.md`、`MIGRATION.md`；
- `motionbridge/mapping/base.py`、`configured.py`、`schema/mapping.py`、`schema/rig.py`、`schema/validation.py`；
- `motionbridge/pipeline/build_condition.py`、`pipeline/run.py`、`kinematics/directions.py` 及现有 CLI；
- `configs/motionbridge/simple_test_proxy.json`、`simple_test_xbot52_mapping.json`、`example_run.yaml`；
- `experiments/motionbridge/20261226-motionbridge-v01-r01/` 的验收报告、指标、测试与真实资产清单；
- TopX 语义编码及真实 rig 提取的既有实验；核对 Bird、Sheep、Go2 资产骨架、原始骨名、层级、权重、正确版本与缓存。不得根据记忆假定文件存在。

开发前记录 Git SHA、工作树、资产路径/哈希、环境与资源可用性，并独立运行 v0.1 已有 CPU 回归。确有资产缺失时登记，不把缺失测试算通过。保留历史产物、其他成员未提交改动；不重写历史实验。正常运行仅依赖 Python、NumPy、SciPy 与现有轻量配置工具。模型专属环境继续隔离；映射本身必须在 CPU 上可执行。

---

## 4. 总体架构

```mermaid
flowchart TD
    A[ProxySpec + Registration + Calibration] --> B[源部件图]
    C[SkeletonSpec + 目标参考姿态] --> D[目标关节树与骨段图]
    B --> E[FunctionalSkeleton 源端]
    D --> F[FunctionalSkeleton 目标端]
    P[共享 MorphologyProfile] --> E
    P --> F
    E --> G[链候选评分与全局分配]
    F --> G
    G --> H[链内有序匹配与可观测性检查]
    H --> I{映射可靠且合法?}
    I -->|是| J[MappingSpec + MappingAudit]
    I -->|部分可靠| K[Partial proposal + 未知链]
    I -->|否| L[拒绝 / 标定诊断]
    J --> M[MotionBridge v0.1 build_motion_condition]
    K -->|显式允许部分映射且通过安全门| M
    M --> N[MotionInitialPose]
    N --> O[Deterministic / UniMate / TopX]
    M --> O
    O --> Q[MotionResult + Blender]
```

公共映射接口必须兼容已有抽象：

```python
class AutomaticMapper(Mapper):
    def resolve(self, proxy, target, config=None) -> MappingSpec:
        ...
```

建议另设 `propose(...)->MappingResolution` 返回有效、部分、拒绝及详细审计。resolve 默认仅返回达到自动验收门槛并通过原 validator 的 MappingSpec；否则抛出结构化错误。允许显式开启 partial 模式，但未匹配部件必须保持 UNKNOWN，且部分结果不能冒充完整映射。

### 4.1 推荐工程结构

在实际 v0.1 包内增量开发，文件名可合理调整：

```text
motionbridge/
  mapping/
    base.py                 # 保持兼容
    configured.py           # 保持兼容
    automatic.py            # AutomaticMapper
    registration.py         # 代理注册、基准与几何检查
    functional_skeleton.py  # 功能链图和原始 ID 溯源
    morphology.py           # 形态类别规则
    candidates.py           # 候选链和边枚举
    scoring.py              # 特征、代价与证据
    assignment.py           # 全局链分配、单调边匹配
    diagnostics.py          # 失败诊断与置信门
  schema/
    ...                     # 向后兼容增量契约
  pipeline/
    run.py                  # 自动映射接入 prepare/inspect
  cli.py                    # 新增 map 子命令，保留旧 CLI
configs/motionbridge/
  morphology/
    humanoid.yaml
    avian.yaml
    quadruped.yaml
  registrations/
  auto_examples/
tests/motionbridge/
  test_registration.py
  test_functional_skeleton.py
  test_automatic_mapper.py
  test_mapping_invariance.py
  test_mapping_integration.py
docs/motionbridge/
  AUTOMATIC_MAPPING.md
  PROXY_REGISTRATION.md
  MAPPING_EVALUATION.md
experiments/motionbridge/20270101-motionbridge-v02-automatic-mapper-r01/
  TASK.md
  COMMANDS.md
  REPORT_zh.md
  FAILURE_ANALYSIS.md
  manifest.json
  inputs/
  ground_truth/
  configs/
  runs/
  metrics/
  previews/
```

禁止核心逻辑依赖实验样本 ID、X-Bot/Bird/Sheep 固定编号、特定文件夹或手写的该模型映射表。

---

## 5. 输入契约设计

### 5.1 ProxyRegistration：一次性代理注册

沿用 ProxySpec 和 MotionObservation，必要信息放入新增版本化注册文件，避免破坏 v0.1 序列化。建议字段：

| 字段 | 含义 | 来源/要求 |
|---|---|---|
| proxy_id, part_ids | 稳定物理部件身份 | 与 ProxySpec/观测一致；part_id 可为无意义 ID |
| morphology | humanoid / avian / quadruped | 允许用户一次声明类别 |
| connections | 真实已知邻接 | 无向邻接皆可，根化后推导近远顺序；缺失显式记录 |
| topology_complete | 拓扑完整性 | 局部代理允许 false |
| body_anchor | 躯干或主结构参考部件/位置 | 允许一次性注册，不等于观测到根轨迹 |
| body_frame | 身体前向、上向、左右手性或已知基准点 | 必要标定；记录来源和误差 |
| calibration | 一段独立的参考姿态观测，或单帧有效观测 | 帧索引、原始时间戳、文件哈希、质量标记 |
| part_geometry | 中心、长度估计、主轴、可选近远端/关节锚点 | 标明真实观测、推导或人为登记 |
| part_names | 可选描述 | 匿名模式中完全隐藏且不读取 ID 中的语义 |
| metadata | 资产版本、来源、单位、坐标约定 | 未标定 Pi3 尺度不得称米制 |

允许人工提供：类别、物理部件间连接、身体基准（例如躯干和前向/上向）、标定姿态；目标 rig 特殊时，可提供一次全局身体基准和有证据的辅助骨标记，必须登记为 assisted 模式。

**不允许自动模式预先提供：** 左翼近端→目标某骨名、左臂→特定目标链、每条源部件的功能角色或目标骨骼配对、由人工映射导出的每边标定旋转、硬编码的目标链清单。已有 v0.1 映射在评价阶段才可作为参考真值。人工干预应在 assisted 或 manual 模式运行，单独计数，不算自动匹配。

没有稳定部件身份或物理连接的未知视频不足以直接开展本轮映射。没有独立身体方向时，对称结构的左右无法由图拓扑唯一推断。禁止默认把画面左侧当作角色左侧。

### 5.2 校准与方向规范

- 沿用 v0.1 的右手系、明确 up/forward/quat_order 约定；注册时使用身体坐标系而非图像左右。
- 用两个独立身体方向及手性构造正交坐标系；有三个非共线参考点时用其推导。检查正交性、行列式、退化、镜像和左右锚点一致性。
- 目标骨架可从可信 rest/reference pose 和 torso 主轴推定身体基准；无法确定时请求一次全局基准，不允许从测试答案回推。
- 用独立标定得到源到目标的固定坐标变换，不能逐帧 Procrustes 配准把错误掩盖掉；严格区分坐标系转换与参考姿态偏置。
- 对源物理部件主轴的正负号，用真实近端/远端标注或可信连接几何确定。如证据不足，返回 SIGN_AMBIGUOUS，不靠逐帧翻转猜测。标定后稳定使用；跨帧连续性修正是上游跟踪职责，需审计。
- 现有 build_motion_condition 先使用 direction_sign / calibration_rotation_wxyz，再调用 transform_vectors。明确新增矩阵作用在哪一坐标系；不得重复应用身体基准旋转或尺度变换。用已知旋转、变换组合测试验证实际输出。
- 参考姿态可以不同（站立、T-pose、鸟翼收拢/展开）；特征应优先使用拓扑、附件位置、相对长度与粗方向。默认保留经标定的实体世界方向，不通过每边强制对齐 rest 来假造完全正确运动。
- 如果需提供相对参考动作的可选重定向模式，必须与默认方向保真模式明确分开，并明确不可观测 twist 与固定偏置的假设。超出本轮能力可只实现默认模式。

### 5.3 FunctionalSkeleton：功能骨架抽象

源端是物理部件图，目标端是关节树。匹配对象统一为“功能运动链 + 有序运动段”，而不是直接将源部件 ID 与关节编号相等。

建议表示：

- functional_root：躯干主结构，原始节点 ID；
- chains：候选功能链，包含 attachment、ordered_segments、root/end、role_candidates、side/frontback、相对长度、几何向量；
- segment_ref：源端保存 part_id；目标端保存真实 parent_id、child_id；
- auxiliary/unknown：辅助、细节、无法判定的节点；
- evidence：依据、有效性、标定哈希、候选置信度、受支持的拓扑。
- 所有虚拟合并/压缩路径保留原始骨段列表。不得实际删除目标骨骼或修改 rig 层级。

注意：目标关节位置是边端点；实体 BBox 中心不是关节。仅有中心和轴向长度时，端点可估计但标为 geometric_derived / heuristic。不能声称由中心距离精确得到关节长度。

---

## 6. 自动映射算法规范

推荐构建轻量、可解释的分层图匹配算法。算法具体实现可优化，但必须保证输入边界、映射合法性与拒绝机制。

### 6.1 步骤 A：构建两侧运动链候选

源侧：

1. 基于已登记连接图验证连通性、根、分支和无环性；对于局部拓扑允许森林（需知道其身体附件），遇到未知结构给出诊断。
2. 从躯干参考节点出发，识别独立的附件运动链；按距根拓扑深度排序近端→远端。
3. 有分支时保留候选，不将不确定的支链自动合入主链。
4. 根据身体坐标、附着点、肢段长度、主轴粗方向、末端分叉等生成候选特征。

目标侧：

1. 用 SkeletonSpec 验证树、拓扑序、rest rotations、偏移及世界关节位置。
2. 以真实骨段边为单位枚举由身体主结构向外延伸的候选路径（需限制最大深度、候选数量并记录裁剪依据）。
3. 识别躯干主轴、近端附件、侧别、前后、末端；区分上级控制骨、肩胛/锁骨、twist、手指/羽毛/脚趾等辅助或细化结构。
4. 可以建立“功能图”的折叠视图用于比较，但最后必须还原成原始环境中确实存在的目标骨段边。零长度骨不得作为观测方向对应目标。
5. 辅助骨判断不得仅由骨长短或名称得出；不能确定就保留候选/拒绝，记录原因。禁止为了映射成功而删掉真正承担功能的边。

### 6.2 步骤 B：共享 MorphologyProfile

类别模板只描述功能结构以及约束，不绑定任何资产的骨名或编号：

| 类别 | 本轮核心功能链 | 可选、不要求自动全映射 |
|---|---|---|
| humanoid | 左/右手臂、左/右腿 | 头、躯干、手指、脚趾 |
| avian | 左/右翼，至少近端与远端；必要时左右腿 | 羽毛细节、尾羽、头颈 |
| quadruped | 左/右前肢、左/右后肢 | 头颈、尾巴、细化足部 |

类别模板可定义附件位于躯干何处、相互对称关系、前后区域、近远顺序、允许的长度比例范围与可选辅助段，而不是固定“每条腿恰好两段”。

鸟类腿/四足远端结构高度多样，不能仅根据从视觉上看起来弯折的方向给某段命名。功能角色、运动链对应与精确解剖名称是不同层级。

类别由用户一次指定即可；分类本身不是 v0.2 必做。对无法支持的形态类别或歧义结构返回 UNSUPPORTED_MORPHOLOGY。类内匹配不要求、也不验收人体→鸟翼等跨形态语义迁移。

### 6.3 步骤 C：链级候选代价

对源链 S 和目标链 T 建立非负代价（越小越匹配），例如：

```text
C(S,T) = w_topo * d_topology
       + w_attach * d_attachment
       + w_geom * d_geometry
       + w_len * d_length_profile
       + w_role * d_role
       + w_name * d_optional_name
```

各项具体意义：

- topology：分支数量、路径深度、近远结构及附件关系；
- attachment：在身体坐标中的左右与前后区域、附着位置；
- geometry：归一化粗方向、相对形状；参考姿态不同或测量不可靠时降低权重；
- length_profile：链内相对长度分布，而不是源与目标绝对长度；
- role：共享类别允许的功能链及候选；
- optional_name：离线词典匹配，例如 left、wing、foreleg 等；只辅助，不覆盖拓扑/几何冲突。

所有距离需归一化、缺失分量重新归一权重，记录实际使用的证据，不能把缺失证据当完美匹配。硬约束如明确的左右冲突、前后冲突、方向退化、非相容类别或不合法拓扑应在评分前剔除。默认不使用模型文本提示、后端 joint_sem 或生成动画反推映射。名称增强模式必须能关闭并有独立指标。

权重可先等权或采用由校准集确定的一组简单可解释参数；禁止按目标模型 ID 维护权重表。冻结阈值后不以 holdout 结果反复改参。

### 6.4 步骤 D：全局链分配

使用 `scipy.optimize.linear_sum_assignment` 或经论证的等价优化，在候选链间做全局匹配。增加 dummy/unmatched 候选，允许源链无对应；不因矩阵大小相同就强制完全分配。

候选目标链可能共享真实骨段或父骨旋转自由度，简单 Hungarian 仅能防止相同候选链 ID 被重复选中，不能自动解决路径重叠。必须做全局边冲突检查；若存在共享真实边或相互矛盾的硬方向，采用约束搜索/动态规划/有限候选重排，或者拒绝冲突链。不能仅通过贪心改掉低分候选来掩盖冲突。

输出：
- 最佳全局分配及总代价；
- 每条被选链的备选候选、分项评分、有效证据数量；
- 排除该链匹配后得到的次优可行全局解或清楚记录近似 margin；
- 无对应、冲突和歧义的链。

最终置信判断必须考虑绝对代价与区分度（margin），而非仅选最低成本。

### 6.5 步骤 E：链内有序边匹配

链数量匹配不等于骨段匹配。需要按近端→远端顺序匹配实体部件与真实骨骼边。

例如动态规划：

```text
D[i,j] = min(
    D[i-1,j-1] + cost(source_segment[i], target_edge[j]),
    D[i-1,j]   + skip_source_penalty,
    D[i,j-1]   + skip_target_penalty
)
```

初始化、终止、边界和回溯必须正确；代价结合相对链位置、相对长度、附着/分支信息及几何证据，跳过项记录理由。源链近端不能匹配到目标远端后再逆序匹配。

必须处理：

- 2→2：直接的一一骨段匹配。
- 2→3：例如目标多了辅助骨或羽毛细分；自动匹配可辨识真实边，未约束骨段由参考姿态/生成先验补全。
- 3→2：不做三段到两段的强行压缩；只能接受可靠的部分映射，报告源部件丢失或需要更复杂优化。
- 根或附件不确定：拒绝该链。
- 候选近远顺序存在多个等价解释：拒绝或输出 assisted proposal。

v0.1 的 MappingSpec/validator 明确拒绝 multi-hop 单边映射，并禁止一个源部件或一个目标边重复出现。故额外目标段不是“自动把同一个方向复制到所有骨骼”。

**关键技术门：** 有真实非零中间骨时，现有方向求解、派生位置掩码和父骨旋转是否仍成立必须通过独立 FK 测试。若只可靠获得非连续边的方向，可仅保留这些边原本能支持的方向约束，取消不具独立锚点的派生位置硬锁；禁止把中间缺失运动伪造成 observed。若现有条件构造不能正确表达这种情况，则显式 UNSUPPORTED_MULTI_HOP_CHAIN / UNSUPPORTED_GAPPED_CHAIN，记录并留待后续版本。不能为了让 2→3 通过而放宽 validator。

可在开发中实现受限的链端点约束扩展，但不能作为本轮必做；它需新的条件语义和可观测性测试，不能暗中改 v0.1 契约。

### 6.6 步骤 F：映射可靠性与拒绝

每条映射保存：
- cost_total、cost_components、best_vs_alternative_margin；
- used_evidence、missing_evidence、hard_checks；
- confidence_kind = uncalibrated_mapping_score（启发式匹配可靠度，不是概率）；
- status = ACCEPTED / AMBIGUOUS / UNMATCHED / REJECTED；
- source_part、target_edge、direction_sign、标定依据、候选列表和拒绝理由。

默认只对可靠匹配创建硬条件。映射置信度与逐帧 MoCap 置信度必须独立保存：部件跟踪准确不代表映射正确，映射正确也不代表每个时间点观测可靠。

建议错误码（可调整命名）：
`MISSING_BODY_FRAME`、`INCOMPLETE_TOPOLOGY`、`AMBIGUOUS_SIDE`、`AMBIGUOUS_FRONTBACK`、`AMBIGUOUS_CHAIN`、`SIGN_AMBIGUOUS`、`NO_CANDIDATE`、`EDGE_CONFLICT`、`INSUFFICIENT_EVIDENCE`、`UNSUPPORTED_GAPPED_CHAIN`、`UNSUPPORTED_MORPHOLOGY`。

安全默认：低可靠性匹配不进入自动生成；部分映射模式明确列出未映射部件和不能约束的目标自由度；人工选取候选后标记 assisted，另行记录而非作为自动成功。

---

## 7. 与 MotionBridge v0.1 衔接

### 7.1 生成标准 MappingSpec

使用实际 schema 中的 MappingSpec、ChainMapping、PartEdgeMapping。最终配置包含：
- 真实 source_proxy / target_skeleton ID；
- 每条被接受功能链的 role、anchor_type、anchor_joint；
- 每个源部件对应的真实 target_parent / target_child、direction_sign、calibration_rotation_wxyz（如需要）；
- map_direction、map_position、map_rotation、missing_policy；
- root_policy、unobserved_limb_policy、reference_pose_config；
- metadata：算法版本、注册/骨架/标定哈希、mapping audit 引用与匹配状态。

防止父骨多子冲突：存在不同源方向约束同一父骨多个子分支时，不能假定独立局部旋转；核对 v0.1 求解器支持范围，冲突不满足时拒绝或明确部分约束。

MappingSpec 保存前通过现有 validate_mapping，再做新增链有序、安全、可观测性校验。原 ConfiguredMapper 仍能加载自动映射导出的 JSON。

### 7.2 条件构建

复用 build_motion_condition、build_initial_pose；除明确修复缺失链/观测语义缺陷外，不重写已验收算法。

- 源部件方向转换为目标方向，按目标 rest offset/骨长进行 Swing/FK。
- 根未观测时不得宣称真实根运动；reference_pose 固定根仅适用于固定躯干或显式参考假设，未知时可 unconstrained。
- 新自动映射默认不能把低可靠性方向、未匹配部件、插值遮挡帧锁死；沿用仿真和现有定量测试明确掩码。
- 方向约束并非完整旋转约束；后端若沿用 neutral twist 6D 硬锁策略，必须显式记录是几何推导近似。保持 v0.1 历史配置默认与回归不变，新策略可选择仅支持的约束。
- 派生位置硬锁需要可靠的固定锚点和连续已知运动链；不满足时不得把假设锚点产生的绝对位置称为真实观测。
- 映射在独立标定段生成，不读被隐藏动作帧或 holdout 目标姿态。给非关键帧注入随机运动后，映射、有效条件和初值不应改变（允许原始 source hash 随原数据改变，比较语义/数值内容与独立 mapping hash）。
- 默认文本仍是可选配置，不自动根据 BBox 编造描述；同输入同 seed 比较时文本一致并记录。非人形 TopX 需与正确目标骨架对应的实际 joint_sem 和正确版本文本 embedding，缺失则报告 BLOCKED。

### 7.3 CLI 与复用

建议新增以下命令，最终以实际代码为准：

```bash
# 一次性注册与映射检查
python -m motionbridge.cli map --config configs/motionbridge/auto_examples/avian.yaml --out runs/map
# 输出 mapping.json、candidates.json、mapping_audit.json、映射可视化

# prepare 使用自动配置或已缓存的 mapping.json
python -m motionbridge.cli inspect --config configs/motionbridge/auto_examples/avian.yaml
python -m motionbridge.cli prepare --config configs/motionbridge/auto_examples/avian.yaml --out runs/prepare

# 公共条件不变，按后端分别运行
python -m motionbridge.cli generate --condition runs/prepare/condition --backend deterministic --config configs/motionbridge/auto_examples/avian.yaml --out runs/ik
python -m motionbridge.cli generate --condition runs/prepare/condition --backend topx --config configs/motionbridge/auto_examples/avian.yaml --out runs/topx
python -m motionbridge.cli verify --run runs/topx
python -m motionbridge.cli export --run runs/topx --config configs/motionbridge/auto_examples/avian.yaml --out runs/topx/blender --render-preview
```

配置示意：

```yaml
proxy: path/to/proxy.json
target: path/to/target_rig.json
mapping:
  mode: automatic
  registration: path/to/proxy_registration.json
  morphology: avian
  use_names: false
  allow_partial: false
  scoring_profile: path/to/frozen_scoring.yaml
policy:
  mode: dense
  target_fps: 30
  reference_pose: rest
  root_policy: reference_pose  # 仅限固定躯干示例
  unobserved_limb_policy: unconstrained
```

原 `mapping: path/to/manual.json` 不变、可照常运行。建议 inspect 显示是否 auto/assisted/manual、是否可用以及后端阻塞状态；map/prepare 没有可靠匹配时返回非零退出码、保留诊断。不允许静默退回历史人工映射。

缓存以代理注册、标定、目标骨架、类别模板、算法版本、评分配置内容指纹为键；任一改变必须失效。不按动作名称缓存，也不持久化不可审计的临时猜测。同一输入重复运行排序与数值稳定。

---

## 8. 验证方案（本轮核心工作）

任务重点是映射正确性与可迁移性，不是比较生成模型风格。先建立冻结的独立映射参考，然后开发和运行自动匹配。

### 8.1 M0：数据盘点与映射真值

建立 `ground_truth/`、`inputs/INVENTORY.json`、`protocol.md`。记录每个源代理、目标骨架、类别、连接、标定、骨骼原始 ID、合法映射集合与不匹配项。

- 人形：现有 Simple_Test 真实木偶、X-Bot；已有 v0.1 MappingSpec 可作为评审参考，不能成为自动算法输入。
- 鸟类：Bird Rig 和/或鹰资产；检查真实 armature 骨名、躯干、翼、辅助骨以及与 TopX 缓存一致性。
- 四足：Sheep 和/或 Go2；识别前后腿、左右及近端/远端；区分真正控制骨与辅助骨。
- 每类构造至少两种独立拓扑的合成/数字代理，包括不同骨长、层级长度及合法辅助骨。
- 数字代理可由独立 FK 骨架产生刚体段方向/中心，加上受控噪声、遮挡；必须明确是 synthetic/digital，不能算实拍。评估用对应关系独立存储，生成器不得把目标骨名、目标边编号、答案隐含在输入 ID 或特征中。
- 对真实 rig 的映射参考，由有骨骼经验的成员独立审阅（建议两人，冲突仲裁）。对合成已知构造保存精确真值。允许等价辅助边的场景预先定义允许集合，禁止测试后新增等价答案。
- 明确 eligible：理论上存在、输入证据足够且 v0.2 下一对一可表达的对应。结构歧义和不支持的边放在拒绝挑战集；不允许根据算法运行结果事后调整 eligible。

### 8.2 最小验证集

建议冻结以下规模，M0 资产不足时先报告并明确调整，不得降低准确性阈值来通过。

| 集合 | 最低规模 | 用途 |
|---|---|---|
| 开发/校准 | 每形态至少 2 个基础配对 | 选择规则、代价权重、拒绝阈值 |
| holdout 基础配对 | 每形态至少 4 个，共 ≥12；每类覆盖至少 2 种独立目标拓扑，其中至少一种未用于校准 | 冻结后一次最终评分 |
| 不变性扰动 | 对基础配对分别执行 ID 匿名、随机关节顺序、整体旋转/平移、统一缩放、参考姿态差异、辅助骨插入等；每种独立统计 | 防止依赖编号、骨名、尺度和位置 |
| 拒绝挑战集 | ≥12 个，总体覆盖对称无朝向、未知连接、前后不可辨、重复候选、错误类别、退化轴/符号、间隔骨段不可表达 | 验证不会强行匹配 |
| 真实历史人形 | standing-lifting_arm、standing-leg-knee、tpose-arms | 自动映射后和手动基准进行 FK 一致性验证 |
| 真实非人形目标资产 | 至少 1 个鸟类 rig + 1 个四足 rig | 验证自动匹配及确定性生成；优先鸟类 TopX 实跑 |

holdout 不得只是同一骨架改名或重排：这些是额外扰动，不应增加独立结构样本数量。允许用合成结构补足规模，但必须分开报告真实 rig 子集、合成子集、实拍与数字代理。真实 rig 的未知辅助骨可以标记不可辨，但不能把所有难样本剔除。若目标资产没有第二种真实 rig 可用，清楚记录通用性只在部分合成构造和可用真实 rig 验证。

将名字增强和匿名模式分开。主验收采用匿名模式、稳定随机无意义 ID、无对应表。真实人形历史 BBox 需在入模前一致替换源 ID、连接与标定索引；输出评分再按外部真值反查，不能向算法泄露历史 part_ids 中的 left/right/arm 等词。

### 8.3 映射指标与最小通过标准

以下是本任务建议的冻结门槛，非已有实验结果。指标单位为逐对应边与逐链，按基础样本统计，另报形态分层与扰动结果。

| 指标 | 计算 | 建议验收 |
|---|---|---|
| 边对应精确率 | 正确接受的 eligible 对应 / 所有自动接受的对应（包含错误及不应接受对应） | ≥95% |
| 边对应召回率 | 正确接受的 eligible 对应 / 全体 eligible 真值 | ≥85%；每形态 ≥75% |
| 功能链正确率 | 正确功能链身份 / 有真值的真链；拒绝不算正确 | ≥90% 总体；逐形态报告 |
| 左右/前后错误 | 已接受的错误侧别或前后功能链 | 0 |
| 结构合法性 | accepted 映射通过现有 validator + 新安全检查 | 100% |
| 歧义安全性 | 设计为不可唯一识别或不支持的对应没有产生未经证实的硬约束 | 100% 安全拒绝/留空；可接受同案例中独立可靠子链 |
| 方向符号 | 对已接受的、有明确近远真值的边，标定方向符号正确 | 100% |
| 重排/匿名/刚体变换/尺度 | 将 ID 逆映射后比较匹配关系；对保持可辨性的扰动一致 | 同一策略下 100% 一致；真实退化改为安全拒绝 |
| 可重复性 | 同输入、同配置重复执行 | 映射语义和排序、评分一致；时间戳类审计字段可不同 |
| 固定骨长与输出有限 | 生成 FK 与目标 rest 骨长误差 | ≤1e-6 BU 或明确单位等效阈值；无 NaN/Inf |
| CPU 成本 | 典型 24–80 关节、≤16 源部件，重复运行 | 建议中位 ≤2s、P95 ≤5s，实测设备/范围另报 |

另报：映射覆盖率、完整/部分/拒绝案例比例；各类别正负样本数量、TP/FP/FN，精确率/召回率分母；拒绝错误对应的比例；候选数量、运行时间；匿名与名字增强差异。不能通过全部拒绝获得高精确率；空分母记 N/A，不当作 100%。统计同一源/目标衍生样本相关性，不把扰动样本当独立证据。置信分数只作阈值和排序依据，不宣称概率已校准。

### 8.4 CPU 单测与旧版回归

必须覆盖：

- ProxyRegistration / FunctionalSkeleton 序列化及 schema 校验，保持 v0.1 读取兼容；
- 源部件图重根化、分支、缺失、循环及局部附件错误；
- 身体坐标基准正交性、退化、镜像、单位、变换顺序、方向符号；
- 从真实目标边构建候选、辅助骨视图保留原始 ID；
- 全局匹配与 dummy，路径重叠和多子冲突拒绝；
- 2→2、2→3、3→2 单调链匹配，不把同一源部件重复使用；
- 无锚点/间隔边时不会产生虚假位置硬锁；unsupported 时给明确诊断；
- 左右/前后对称与无基准拒绝；名称与结构冲突时安全处理；
- 名称完全去除、部件/关节重排、非 BFS、根索引非零、非单位 rest rotations；
- 参考姿态变化、标定 ID 哈希变化导致缓存失效；
- 固定映射跨新动作复用；隐藏帧扰动不会影响映射、条件和初值；
- 稀疏、密集、遮挡、部分缺失的掩码和 provenance；不锁未观测速度或 twist；
- 保留 v0.1 原 CPU 单元测试、历史回归、两模型适配器 dry-run，不降低原验收阈值。

### 8.5 人形真实视频回归

使用历史 3 个 Simple_Test 动作、原始 BBox 和同样参考姿态/时间轴/关键帧/后端策略。用相同校准和映射策略，分别运行历史人工 MappingSpec 和匿名自动 MappingSpec。

在已确认相同的映射边、方向变换、锚点与策略下，应得到相同的 MotionCondition 和确定性 FK；以实际内容比对，允许不同 metadata 与 hash。相同策略建议保持历史冻结阈值：FK RMS ≤1e-5 BU、旋转均值误差 ≤1e-3°、骨长误差 ≤1e-6 BU。若自动匹配或校准与手动基准不同，独立检查真值、原因、实际方向与 FK 误差，不能为了回归通过硬改成手动映射。

至少选一个 60 帧窗口做两模型 adapter dry-run；若环境与资产可用，复跑一次 TopX 和/或 UniMate（建议 TopX 优先）确认新 prepare 没有绕过映射或破坏原生特征。既有 GPU 模型功能已在 v0.1 验收，不要求重复大量消融。

### 8.6 非人形目标骨架与真实代理闭环

**A. 数字代理控制测试（必须开展）**

鸟类：选择可用真实 Bird Rig/鹰，以独立数字代理构造左右翼近端和远端动作。至少包含：
1. 单左翼抬起，右侧保持未约束/参考；
2. 单右翼动作，检查侧别；
3. 双翼不同步运动，检查链分配与近远顺序；
4. 一段远端缺失或遮挡，验证不凭空锁约束。

四足：至少一个 Sheep/Go2 真实 rig，构造四条承重运动链的非同步动作；包含前后肢区别与一组近远段数不等案例。无需声称生成自然步态或解决脚底接触。

每次只更换配置与资产，公共算法不能改模型特定索引。输出自动映射覆盖图、源/目标可比方向、未约束骨骼、初值及实际 FK。鸟类至少一个窗口（建议 60 帧、30 FPS、固定 seed42 和明确文本策略）分别运行 Deterministic 和 TopX，UniMate 视已准备的 rig 条件和显存可用做可选运行。四足至少 Deterministic 实跑；TopX 可作为扩展。TopX 需核对真实 J、缓存顺序、rest delta、文本编码和 FK。

**B. 实际物理代理（依赖 MoCap 组）**

优先固定躯干、左右翼有清晰近远段的鸟形简易实体代理。准备稳定部件 ID（可用颜色/AprilTag 等供上游注册）、拓扑、身体前向/上向和静态标定；单独拍标定段和动作段。至少录 3 条短视频：左翼单动、右翼单动、双翼非同步，条件允许再加遮挡一条；以 MoCap 真实输出建立 MotionObservation，报告观测覆盖率、缺测、源时间轴。固定根为实验假设，不能把躯干初始位置称为实测根运动。

真实视频均不得使用人工源→目标配对表，人工只做事先定义的物理注册与独立映射参考。至少一个真实窗口完成 Deterministic + TopX 的生成及 Blender 导出回读，展示原视频/源部件方向/目标映射/结果同时间轴对照。

如果实体代理或上游数据尚未具备，明确标注 B=BLOCKED；先完成 A，不以数字代理填充 B。报告真实项目目标还有何差距。MoCap 三维精度以独立真值计划验证，不用生成效果间接证明捕捉正确性。

### 8.7 评价输出

- `mapping_case_results.csv`：每个样本、类别、模式、合法性、召回与准确率、覆盖、状态、耗时、标定引用；
- `mapping_edges.csv`：源部件/目标边、真值允许对应、是否接受、正确性、代价分项/证据、拒绝理由；
- `mapping_summary.json`：冻结版本、指标分母、独立样本数、各形态/匿名/名字增强/合成/真实分组；
- `invariance_results.csv`、`rejection_cases.csv`、`legacy_regression.csv`；
- `backend_smoke.csv`：同条件 SHA、实际模型、帧数、骨长/方向/位置/局部旋转残差、非目标漂移、Direct–FK 差、耗时及限制；
- 逐案例图：源图(部件、身体轴)与目标骨架（真实边、功能链），用颜色对照匹配关系、未匹配和拒绝，至少展示三类成功与两个失败样本。动画预览不得替代数值评价。
- `run_record.json`、导出回读 JSON、`motion.npz`、至少一个可编辑 GLB/FBX 与 Blender 工程，保留完整数据可追溯来源。

---

## 9. 实施顺序与人员建议

| 阶段 | 工作 | 阶段验收 |
|---|---|---|
| M0：审计与冻结 | 确认 v0.1 基线、资产、代理注册规范、独立映射参考、划分校准/holdout | 资产清单、协议、旧测试记录 |
| M1：注册和功能图 | 体坐标、源部件图、真实目标边图、三类模板 | 合成图测试、退化和符号测试 |
| M2：自动匹配算法 | 候选提取、评分、全局链分配、链内 DP、拒绝和审计 | 自动生成合法 MappingSpec；匿名校准样本通过 |
| M3：集成 | 接入 CLI、缓存、条件构建、旧版回归及安全测试 | map→prepare→generate 可复现；旧接口不变 |
| M4：冻结评分 | 运行 holdout、真实 rig 验证、扰动及拒绝样本 | 独立映射指标与失败分析 |
| M5：动画闭环 | 人形真实输入和非人形数字/物理代理，后端实跑和导出 | 可编辑动画、同条件审计、实拍阻塞状态 |
| M6：归档 | 文档、命令、产物清单、版本与团队知识库 | 新成员独立复跑；按规范提交 |

建议两名 MoCap 同学负责代理注册、真实视频/捕捉可信性；两名 MoGen 同学分别负责自动映射与条件/后端集成。可以并行开发，以注册文件和 MotionObservation 作为稳定交付边界。人员、工期由实际资源调整，不假定测试资产已拥有或已经落地。

建议按 1–2 周完成核心工程；真实代理拍摄与标注的依赖单独排期，避免阻塞 CPU 算法与数字 rig 验证，也不能因为延后拍摄而宣称项目闭环已完成。

## 10. 交付与状态定义

### 10.1 必交产物

1. AutomaticMapper、FunctionalSkeleton、注册规范和三类通用 MorphologyProfile（不依赖具体骨架预制配对）。
2. ConfiguredMapper 向后兼容、可独立运行的自动映射 CLI 与明确错误码。
3. 生成合法 MappingSpec、候选明细、置信/拒绝诊断、配置示例与缓存溯源。
4. 冻结的独立映射参考与评价协议；CPU 测试、回归结果、holdout/分层指标和失败分析。
5. 人形真实输入和非人形真实目标 rig 的配置、数字代理输入、结果以及实际生成/导出证据。
6. 真实物理代理闭环结果或明确的资源阻塞、补拍计划。
7. 模块中文文档，解释自动算法与允许的人工先验、不支持情形，实现接口及数据格式。避免只写运行命令不解释算法。
8. 正式实验目录的 TASK.md、COMMANDS.md、REPORT_zh.md、FAILURE_ANALYSIS.md、manifest.json、数据/权重/配置/代码 SHA、实际命令、产物路径与完整审计。大文件按仓库现有规则本地/云盘归档，不上传模型权重或不允许分发的资产。

### 10.2 验收状态（分别报告）

| 维度 | PASS 条件 |
|---|---|
| 工程核心 | 注册/三类模板/映射/拒绝/CLI 均通过；新旧 CPU 测试与旧回归通过 |
| 自动映射 | 冻结 holdout 达到 §8.3 门槛；无不合法边、无左右/前后错配、无危险歧义强锁 |
| 模型/导出 | 人形实际 BBox 与鸟类真实 rig 的可用测试跑通；鸟类至少 Deterministic + TopX、四足至少 Deterministic，保留回读 |
| 真实物理闭环 | 鸟类真实物理代理完成自动映射、条件构造、实际生成、导出，有真实视频及观测来源 |

总状态：
- **PASS (v0.2 full)**：四个维度均满足。
- **CORE PASS / physical BLOCKED**：前三项均满足，但缺乏真实代理、视频或上游可用 MoCap；明确为完整任务 PARTIAL，不宣称非人形实拍闭环。
- **PARTIAL**：部分核心模块或模型/资产/导出未完成，且不存在已知安全门绕过；列出阻塞与下一步。
- **FAIL**：核心旧版回归破坏、冻结映射指标不达标、出现错误侧别/歧义硬锁、映射数据泄露、虚构观测或伪造运行证据。不得为了标 PASS 删除困难样本或降低冻结阈值。

报告分开陈述“执行成功、映射精度、生成控制、真实捕捉精度、感知/物理动画质量”。不能用后端成功导出证明映射准确，也不能用源与生成结果一致证明源观测真实正确。

## 11. 给执行 Agent 的最终指令

以当前仓库 MotionBridge v0.1 为基线增量实现，不重新搭一套工程。先独立审计资产和旧回归、冻结自动映射评价协议，再开展 CPU 核心设计，最后接入生成模型。允许主动选择更好的候选提取、评分和匹配优化方式，但必须满足配置不含逐部件目标映射、无在线 Agent、固定骨骼合法性、可观测性保护、低置信拒绝、匿名/重排泛化及可复现的原则。

优先完成能够实际使用的自动映射功能，不把任务变成只写理论方案或大量无关生成消融。若发现结构信息不足，明确需要哪一项物理注册信息；可以输出局部可靠映射，但不能假装完成未知自由度。保持现有模型接口和历史记录，产物须由新组员按文档独立复现。

**最终验收问题：当我们更换一个结构相近的实体代理及其对应角色骨架时，能否只登记物理拓扑、身体基准与标定数据，不再手工指定每个部件对应的目标骨骼，系统便可自动生成映射，并在无法唯一判断时明确拒绝，然后通过已有 MotionBridge 生成可编辑动画？**