# 实现与验收状态

对照 `heterogeneous-distributed-simulator-design.md` v1.0，当前交付为可运行研究原型。原始设计保留，不把计划中的所有可选研究扩展改写成完成状态。

| 阶段 | 已交付 | 验收依据与边界 |
|---|---|---|
| P0 | 不可变 schema、单位、规范化/哈希、discrete/UMA/two-host profile、三类非 LLM builder | 非法输入拒绝、配置 round-trip、图导出；数值全为 synthetic |
| P1 | 稳定 heap、startup/body、同刻完成优先、零时长 closure、固定 compute/copy、slot、可重放 trace | 单请求 6.1 ms；两请求 9.1 ms；独立/共享槽 fork 2/4 s；长期时间与高带宽舍入回归 |
| P2 | 物理 pool 归一、对齐整数分配、原子多 pool 输出/workspace、pin/refcount、复制去重、staging、输出回传 | UMA 6 GiB/8 GiB、fan-out 一个副本、OOM 无部分提交、source 到最后读取完成才释放 |
| P3 | transfer weighted max-min、逐 channel limiter、共享物理预算、generation、服务/容量积分、资源顺序解释 | 两流在 7/11 s 完成；parking-lot 5/5/95；full/half duplex；ring 理想 10.2 s |
| P4 | 分段常量轨迹、暂停恢复、独立 RNG、预生成 Markov 网络/Poisson arrival、独立 run 统计、测量格式、copy 拟合与留出验证 | 100→50 带宽 oracle 为 15 s；暂停恢复为 13 s；重放查询不采样；真实设备验证仍待测量 |
| P5 | fork-join/image/tiled GEMM；Transformer prefill/decode、GQA、append KV、TP collective、PP microbatch、按需 offload 重载、LLM marker 指标 | 相同 engine 无 LLM 分支；TP/PP/多请求测试；offload 增加流量并降低设备常驻权重峰值；动态 serving 扩展另列 |
| P6 | evaluator/cache、placement 枚举、rank 贪心规划、budget sweep、经验 Pareto、条件/全局下界、gap、有限 A 层调度 oracle | 31 s FIFO 的小图可证明固定计划最优为 22 s；预算耗尽只报告 incumbent/bound；不证明全局 route/placement/变换最优 |

## 模块路径

- `spec/`：静态语义、输入格式与能力校验。
- `compiler/`：通用执行图、合法路由/多段 staging、collective 展开。
- `models/`：计算成本、原子内存管理、外生网络过程、校准接口。
- `runtime/`：事件、活动状态、仲裁、不变量与仿真时钟。
- `scheduling/`：FIFO、critical rank、memory-aware、oracle start order。
- `workloads/`：所有领域特定内容，仅生成通用对象。
- `analysis/` 与 `io/`：指标、解释、bounds/search、完整实验产物。

ready 候选由 predecessor 计数与 successor 索引驱动。分配释放、完成、到达与容量事件触发候选检查，不使用墙钟轮询。当前在事件边界重检 ready 候选并重算活跃流，保留显式 blocker 现场；尚未做全量 resource→waiter 增量调度优化。引擎只遍历正在执行的活动，完成时只检查该活动自己的输入输出能否释放。`tests/invariants/test_engine_reference.py` 用固定场景的哈希锁定编译计划、结果与关键路径；性能改动不得改变这些哈希，语义改动需经审查后重新记录。trace 目前驻留内存，适用于研究原型规模；大 trace 可通过级别裁剪。

## 明确的模型边界

开启不变量检查时，引擎在事件边界检查正在执行的活动状态和工作量，在活动开始和完成时检查工作量，并在运行结束时检查所有活动，包括尚未开始或已完成的活动。

1. Compute 是不可抢占、固定时长，并独占所需内存服务组；共享算法仅处理 byte-rate transfer。时变 kernel 内部 IO 需要未来的 phased/normalized-progress 模型，当前拒绝混用。
2. Startup/传播为固定 phase，保守持有 slot/exclusive gate；传输在时延阶段也会挡住需要同一资源的独占计算：网络信道若声明了设备的内存带宽，该设备的计算要等传输结束才能开始，因此网络信道不应声明内存带宽。传输端到端流体服务，不模拟包、TCP、store-and-forward 协议或无线 MAC。多个 memory endpoint 的 staging 是多个独立 whole-tensor hop。
   - 信道时延默认固定。`latency_processes` 可给每条信道一条分段常量的额外时延轨迹（非负，加在声明的时延之上，多信道路由逐段相加），`markov_latency` 可预先生成随机轨迹。传输在开始时取值一次，中途变化不影响它，因此后出发的传输可能先到；模型没有按序交付，也不描述单个包的抖动。路由选择与静态下界仍只用声明的时延；`exclusive` 模式和路由 slot 会在整段时延内被占住。不启用时结果与配置哈希不变。
   - 启用带宽或时延轨迹时，运行不会生成 `bounds.json`。
   - 同时的传输默认平分带宽。把一条链路资源（例如上行）设为 `policy: fifo` 后，传输逐个发送，先结束启动阶段（每跳固定时间、时延和额外时延之和）的先发，启动阶段不占链路，可与容量轨迹和断线一起使用。只支持 `network_mode: fluid`，其他模式报错。`exclusive` 与 `shared` 两个值对运行没有影响。没有优先级或分段：小传输（如单个 token 的激活或 token 回传）会等在前面的大 prompt 之后；需要多条 fifo 资源的传输在等其中一条时，也会挡住另一条上排在它后面的传输。排在最前的传输即使被别的共享资源或自身的最大速率限制，也保留位置：这条链路可能有一部分空闲，后面的传输仍要等。如果那个资源的容量一直为零，运行以 NO_PROGRESS 结束，尽管后面的传输本来可以完成。链路上各传输的时延不同，或容量随时间变化时，先计时延、后计字节的顺序只是「先发送、再传播」的近似。
3. Replica 只表达不可变版本，禁止同活动输入/输出 allocation 重叠。当前没有一般 view/alias byte range；UMA 地址视图共享物理 pool，不能当成另一份容量。
4. 显式 reload/offload 采用每次消费者读取后释放临时副本；不是自动 eviction、重计算或双缓冲最优策略。没有承诺任意 scheduler 的时间随内存预算单调。
5. Transformer 是普通/GQA、合成成本、未融合 decoder 模型。KV 是初次 prefill 后逐 token 增量 block，保留至 run 结束。默认不含 embedding 与输出层（见下文 `vocab`），没有采样计算、动态 batch fusion、分页/共享前缀/COW 或真实模型权重加载。
   - Token 交付以到达入口内存池（第一个 stage 的 rank 0）为准。4 字节的 token 经声明的硬件路由回传，下一步 decode 等它到达后才开始，所以 TTFT/ITL/TPOT 都含回传。张量并行时，每个 rank 收到 token 后各自在本地做 embedding，代价为零。
   - `layers_per_stage` 指定每个 stage 的连续层数，省略时近似均分。`weight_bits` 只改变权重的存储与读取字节；激活、KV 与算力仍按 `dtype`，反量化开销未建模。
   - 算子粒度有两种。默认每层 9 个算子逐个排队：多个请求在同一设备上会逐算子交错，流水并行的并发吞吐被明显低估，因此只适合单个请求在途的场景。`fuse_stages=True` 把每个请求、每一步在一个 stage 上的全部层合成一个不可中断的算子，计算量与读写字节之和不变；只计一次启动开销，耗时取总计算与总内存时间的较大者，不含层内临时激活的峰值内存。它不支持 `offload_pool`。
   - `fuse_stages=True` 且一个 stage 有 p 台设备时，每层拆开给全部设备（张量并行，稠密与 MoE 都支持）：每台每层两个算子（注意力、MLP/专家），各接一次求和，每步末尾再有一个算子（最后的残差与输出层）。注意力头、KV cache 和每个专家的矩阵都除以 p（按 exo 的做法，不是把整个专家放到某一台）；归一化、残差、embedding 和输出层每台完整做一份，每台自己选出 token，所以不传 token id，prompt 一开始就在每台上。p 必须整除 heads、kv_heads、intermediate 和 expert_intermediate，例如 Qwen3-235B（4 个 KV 头）不能用 3 台，会报错。不支持与 `expert_offload` 同用。
     - `build(exchange=…)` 选求和方式：`ring`（2(p−1) 轮，每轮 1/p）或 `direct`（每两台之间有直连：2 台或不足 64 KiB 时一轮互发整个向量，否则两轮、每轮 1/p，按 MLX 的规则）。求和的加法和读取计入下一个算子，不另计启动开销；求和期间的软件时间须写进链路时延。
     - 近似：每步的启动开销由 2L+1 个算子承担，硬件的 `launch_s` 要相应放大；同一设备有多个请求时，ring 与分段 direct 的中间步骤要等正在运行的算子结束。
     - 张量并行应当用 `policy="fifo"` 的链路。用平分带宽的链路时，各 rank 一旦错开，同方向的两条消息会一直重叠，prompt 阶段最多慢约一倍；这是模型假象，按顺序发送后与公式相差约 1%。
   - 混合专家（MoE）模型用 `experts`（每层专家数 E，0 为普通稠密模型）、`experts_per_token`（k）、`expert_intermediate`、`shared_experts`、`dense_layers`（前若干层仍是普通 MLP）表达，`expert_bits` 单独给出非共享专家的存储位数，`head_dim` 允许 heads × head_dim 不等于 hidden。权重按全部专家计容量；每步读取全部非专家权重、共享专家，以及非共享专家的期望不同个数 `E × (1 − (1 − k/E)^n)`，n 为该步 batch × 序列长度。计算量按每个 token 用到的 k 个专家与共享专家计。
     - 假设：每个 token 均匀、独立地选专家，且每次都读期望值，不抽样。没有热门专家、专家缓存或预取；router 的权重与计算、专家输出的加权求和未计。
     - 只支持 `fuse_stages=True`，其余组合报错。DeepSeek 的压缩注意力（MLA）未建模：它同时改变注意力权重、计算量和 KV 大小，不只是 KV 大小。内存放不下模型、只从 SSD 读取所用专家的情形也表达不了，重载总是搬运整个张量。
     - `build(expert_offload=…)` 让某个 stage 的 n 个 MoE 层把非共享专家存放在另一设备的内存并由它计算（对应 llama.cpp 的 `--n-cpu-moe`）。这样的每层拆成两个依次执行的算子，激活经声明的路由往返；其余层仍合成一个算子，排在最后。层的先后不影响每步的总工作量。多个请求在途时，两个设备可以同时处理不同请求。
   - `vocab`（默认 0，即不建模）加入输入 embedding 和输出层，各 hidden × vocab 个元素，只支持 `fuse_stages=True`。输出层存放在最后一个 stage，每步完整读取一次，计算量只算每条序列的最后一个位置（prompt 步也一样），存储位数可由 `output_bits` 单独给出。embedding 以 `weight_bits` 存放在第一个 stage 的内存，只占容量，读取的几行不计。两者共用同一矩阵（tied embedding）的模型、采样的计算未建模。
   - `batch` 是静态批：整批同时开始和结束，每步只读一次权重，token 回传为每条序列 4 字节。`llm_metrics` 的 `delivered_tokens` 和 `output_tokens_per_s` 计入批内全部序列，`batch_size` 给出批大小；TTFT、ITL、TPOT 按步计。
   - 支持范围：TTFT 和 TPOT 以 token 到达入口 rank 为准，其正确性以「每个计算设备只访问一个内存池，且不混合流水并行与张量并行」为前提。混合并行时，各 rank 收到 token 就开始下一步，不等入口 rank；入口设备若能直接访问末 stage 的内存池，也会在 token 交付到入口之前开始下一步。两种情况都会使下一步提前，尚未修正。
6. Collective 支持显式 ring 消息和 reduction/local pack IO；relay sync 是收到 whole chunk 后的元数据交接。没有 NIC 内核、in-place alias 或网络内 reduction；缓冲区保守分开分配。理论 ring 测试显式关闭局部计算/pack 成本，并固定合法直达路由。
7. Oracle 只证明固定 A 层 execution 的 schedule 最优；枚举全体拓扑 start order，按顺序最早启动，允许等待未 ready 的 head 来主动空闲。常量、无抢占、独占服务保证给定 start order 的最早启动不劣于延迟启动；这个论证不适用于 fluid sharing/时变资源/动态 eviction。达到枚举或仿真上限时不报告证明完成。
8. 全局 compute 依赖下界只在固定 workload/算法变换集合与乐观 profile 前提下成立。执行图负载界固定 placement/routes。没有泛化 Hong–Kung 定理、通用异构 cut LP 或完整多目标最优 frontier。
9. 未实现故障/重试、checkpoint、能耗/成本模型、抢占、动态 DAG_APPEND/continuous batching。有限请求与自回归序列预先展开；公开策略只见当前只读 snapshot，不能读取未来环境。

## 可复现验收

```sh
uv sync --locked
uv run pytest -q
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv build
uv run heterosim demo pipeline --output runs/acceptance
uv run heterosim replay runs/acceptance
uv run python examples/research.py --output runs/research-acceptance
```

结果目录遵循第 21.4 节，额外保存 execution、timeline、graph、critical_path 和静态 bounds。`failure_snapshot.json` 只在无进展/截断时存在。`oracle/best` 保存所选 start order，可用普通 `replay` 复现；scope 和穷尽标志写入 `oracle.json`。

`critical_path.json` 中的关键路径及其 `accounted_path_s` 只用于解释一次调度。并列的零时长活动允许多条路径，即使调度和完成时刻相同，选出的路径和 `accounted_path_s` 也可能不同。实验比较不能把这两项当作性能指标。

真实校准必须提供真实硬件与软件标识、测量时间/方法/来源、同步完成时刻，并分离 calibration/validation。当前测试验证合成数据拟合及留出误差流程，没有据此宣称经验精度。

## 可视化工作台

已新增英文 React/TypeScript 工作台与可选 FastAPI 服务，入口为 `uv run --extra web heterosim ui --runs-dir runs`。支持表单与高级配置、校验预览、单次仿真队列与取消、拓扑/DAG、时间线回放、资源曲线、trace/失败诊断及最多四个 run 对比。CLI 与 Web worker 共用运行和导出应用服务，不改变引擎语义。

结果图表读取已有产物；不提供伪实时进度或从缺失 trace 推测曲线。既有 CLI、sweep/oracle 子目录可只读浏览。首版不包含拖拽建图、搜索启动界面、账户和协作功能。运行与打包见 [工作台指南](workbench.md)。
