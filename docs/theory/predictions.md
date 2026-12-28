# 协同推理的可检验预测（Q1–Q5）

本笔记给出仿真结果出来之前写下的预测。所有结论都只在「仿真器声明的合成成本模型」内成立，不是对真实硬件的预测。

- 可计算形式：`docs/theory/predictions.py`（只用标准库）。
- 参考点（负责人定：prompt 256、decode 8 步、上/下行 100/300 Mbit/s）的数值表：`docs/theory/reference_predictions.txt`，由 `uv run python docs/theory/predictions.py` 生成。
- 最初冻结的数值表（prompt 512、decode 32 步）：`docs/theory/pilot_predictions.txt`，写下时没有读任何研究结果，保留不动。此后 experimenter 报告 6 个确定性试点与 `pipeline_request`、`spill_step` 一致到 6 位小数，所以单请求部分不再是盲测；多请求和不稳定部分没有与任何结果比较过。
- 数值自检：`uv run python docs/theory/check_predictions.py`（第 9 节）。

状态标记：**已证明**（在声明的模型内严格成立）、**近似**（启发式，给出已知误差）、**猜想**。

## 0. 符号与仿真器参数的对应

| 符号 | 含义 | 仿真器中的来源 |
|---|---|---|
| $L, h, f$ | 层数、hidden、MLP 宽度 | `TransformerConfig.layers / hidden / intermediate` |
| $k_w$ | KV 宽度 `kv_heads * hidden / heads` | 同上 |
| $e_a$ | 激活每元素字节数（bf16 为 2） | `dtype` |
| $e_w$ | 权重每元素字节数 `weight_bits / 8` | `weight_bits` |
| $P$ | 每层权重元素数 $2h^2+2hk_w+3hf$（gated MLP） | 由形状决定；70B 为 $8.556\times10^8$ |
| $w = P e_w$，$W = Lw$ | 每层、全部权重字节数 | 70B、4.5 bit：$w=0.481$ GB，$W=38.50$ GB |
| $a = h e_a$ | decode 时每跳传的激活字节数 | 70B：16384 B；prefill 为 $n_p a$；token 回传为 4 B |
| $n_p, n$ | prompt 长度、当前上下文长度 | `prompt_length`，`prompt_length + step` |
| $F_s, M_s, \ell_s$ | 设备 $s$ 的有效算力、内存带宽、每算子 launch | kernel `effective_ops_per_s`、`mem_bw` 资源容量、`launch_s`；`DeviceClass.flops / memory_Bps / launch_s` |
| $L_s$ | stage $s$ 的层数 | `layers_per_stage` |
| $d_j, B_j$ | 第 $j$ 跳的单向时延、带宽 | 路由上各 channel 的 `latency_s` 之和、`min(uplink, downlink)` |
| $S$ | 流水并行的设备数（stage 数） | `len(stages)` |
| $p$ | 张量并行的 rank 数 | `len(stages[0])` |
| $R, W_{\text{over}}$ | 溢出权重的读入带宽、溢出字节数 | `ssd_Bps` 或 `pcie_Bps`；`single_device_spill` 的 first-fit 结果 |
| $N$ | 同时在途的请求数 | `microbatches` |

计费规则（读代码所得，B1/B3/B5 自检与引擎逐位一致）：每个算子耗时 $\ell + \max(\text{FLOP}/F,\ \text{读写字节}/M)$；每次传输耗时 $d + \text{字节}/\text{速率}$，先付时延再流字节；溢出权重每次使用前重新读入，且不与计算重叠。

## 1. 流水并行，单请求的 TPOT 与 TTFT

**假设**：单请求、系统空闲、容量恒定；连续层切分；每个 token 结束时回到第一台设备。

**结果（已证明）**：

$$\text{TPOT} = \underbrace{\sum_{s} L_s\, c_s(n)}_{\text{计算/内存读取}} + \underbrace{\sum_{j=1}^{S} d_j}_{\text{逐跳时延}} + \underbrace{\sum_{j=1}^{S-1}\frac{a}{B_j} + \frac{4}{B_S}}_{\text{逐跳传输}}$$

共 $S$ 跳：$S-1$ 跳前向加 1 跳回传；$S=1$ 时没有任何跳。$c_s(n)$ 是设备 $s$ 上一层九个算子的耗时之和。当所有算子都受内存带宽限制时（判据见第 2 节）：

$$c_s(n) = 9\ell_s + \frac{w + 19a + 6k_we_a + 2fe_a + 2nk_we_a}{M_s}$$

TTFT 结构相同，把序列长度换成 $n_p$：前向每跳传 $n_p a$ 字节；大矩阵乘在 $n_p > n_b$ 时转为受算力限制，此时 $\text{TTFT} \approx 2PL\,n_p/F + \sum_j d_j + n_p a\sum_{j<S} 1/B_j$（近似，忽略 attention 与小算子；精确值用函数算）。

**与带宽无关的时延门槛（已证明）**：设各跳时延都是 $d$，则达到速率 $r$ 的必要条件是 $d \le (1/r - C)/S$，$C=\sum_s L_s c_s$。即使设备无限快也要求 $d \le 1/(rS)$：5 token/s 要求 $d \le 200/S$ ms，1 token/s 要求 $d \le 1000/S$ ms。试点参数下（两张数值表里都有，随上下文长度只在第四位有效数字上变化）：

| 集群 | 5 token/s 允许的最大 $d$ | 1 token/s 允许的最大 $d$ |
|---|---|---|
| mini ×2 / ×4 / ×8 | 不可能（任何时延） | 305 / 152 / 76 ms |
| gpu_desktop ×2 / ×4 / ×8 | 50 / 25 / 12 ms | 450 / 225 / 112 ms |

若时延满足三角不等式，还有 $\text{TPOT} \ge C + 2d_{\max}$（token 必须到最远的设备再回来）。仿真器里时延是每条 channel 的自由参数，这个界只在生成器给出的时延满足三角不等式时适用。

**带宽何时重要**：decode 每跳只传 16 KB，$a/B = d$ 的临界带宽是 $a/d$（$d=20$ ms 时约 6.5 Mbit/s）。高于它时 decode 只看时延。prefill 每跳传 $n_p a$（512 token 为 8.4 MB），100 Mbit/s 上每跳 0.67 s，所以带宽影响 TTFT 而基本不影响 TPOT。

**可检验预测**：固定设备，TPOT 对 $d$ 是斜率恰为 $S$ 的直线，截距为 $C$；把带宽从 100 Mbit/s 提到 1 Gbit/s，TPOT 变化小于 $S\cdot1.2$ ms，TTFT 下降约 $(S-1)\cdot 0.6$ s（prompt 512；prompt 256 时减半）。

**函数**：`pipeline_step`、`pipeline_request`、`max_latency_for_rate`、`tpot_bounds`（返回 `analysis.bounds.Bound`）。

**界面说明（英文）**：*Each new token has to visit every device in turn and then come back to the first one. Its time is the sum of three parts: reading the model weights on each device, one network delay per hop, and sending a small 16 KB message per hop. More devices do not make a single answer faster: they only add hops. Network speed (bandwidth) hardly matters while tokens are being generated; network delay does. Bandwidth matters for the wait before the first token, because the whole prompt is sent across each hop once.*

## 2. 网络免费时的上限

**结果（已证明）**：任何流水并行切分下，单请求 $\text{TPOT} \ge \sum_s L_s w / M_s \ge W / \max_s M_s$。

证明：每个权重张量每个 token 恰被一个算子读一次，该算子耗时不小于其字节数除以所在设备的内存带宽；同一 token 的所有算子在依赖图上是一条链，耗时相加。网络、launch 和算术只会增加耗时。

**负责人的猜测成立**：内存带宽 100 GB/s 的设备跑 38.5 GB 权重，$W/M = 0.385$ s，网络免费也只有 **2.60 token/s**；按 40 GB 算是 2.5 token/s，按精确 4 bit（34.2 GB）算是 2.9 token/s。达到 5 token/s 至少需要 $M \ge 5W \approx 193$ GB/s。gpu_desktop（400 GB/s）的上限是 10.4 token/s，laptop（60 GB/s）是 1.56 token/s。加多少台设备都不改变这个上限，因为流水并行不能并行地读一个 token 所需的权重。

**何时受内存带宽限制**：大矩阵乘的算术时间是 $2P/F$，内存时间是 $Pe_w/M$，所以 decode 受内存带宽限制当且仅当 $n_b \equiv F e_w/(2M) > 1$。mini 为 14，gpu_desktop 为 21，laptop 为 9.4。prefill 在 $n_p > n_b$ 时受算力限制，这时提高内存带宽对 TTFT 没用。

**对 TTFT 的推论（近似）**：mini 上 prefill 的计算约为每个 prompt token 27 ms，与网络无关，所以只算计算，10 s 内最多约 365 个 prompt token，30 s 内约 1095 个（gpu_desktop 为 2191 与 6574 个）。参考点（4 台 mini、30 ms）的预测 TTFT：prompt 64 为 2.1 s，256 为 8.2 s，512 为 16.4 s，1024 为 32.9 s。「可交互」的 TTFT 门槛因此取决于 prompt 长度的选择：256 时 2 到 4 台 mini 过得了，8 台、100 ms 时是 10.2 s，刚好过不了。

**可检验预测**：把链路时延设为 0、带宽设为极大，mini 集群的 TPOT 应为 0.391 s（$W/M$ 加 3.6 ms launch 加 2 ms 激活读写），与设备数无关。

**不成立的情形**：结论依赖「每个 token 完整读一遍全部权重」和合成的 $M$。稀疏读取、更低比特的权重、同一 stage 内对多个请求做 batching（第 5 节）都会改变它。它与「token/s ≈ 内存带宽 ÷ 模型大小」这条经验法则一致，但没有用真实设备校准。

**函数**：`weight_read_floor`、`memory_bound_crossover`。

**界面说明（英文）**：*To produce one token the devices must read through all of the model's weights once, one device after another. A device that can read 100 GB per second needs about 0.39 s to get through 38.5 GB, so when each device holds a block of layers, a single answer produced one token at a time cannot go faster than about 2.6 tokens per second, even with a perfect network and however many devices join. This holds for a model whose weights are all used for every token and are stored at 4.5 bits each. Splitting every layer across devices can go past this limit, but only on a fast local network: two small devices reached 0.285 s per token in the simulation. A block-by-block split lets a group run a model none of them could hold alone; it does not make one answer faster than a single such device with enough memory would be.*

## 3. 张量并行与流水并行

**同步次数（已证明，引擎在 $p=2,3,4$ 的小例子上吻合到 $10^{-4}$）**：每层两次 ring all-reduce，每次 $2(p-1)$ 轮串行的跨设备传输，所以每个 token 的关键路径上有 $4L(p-1)$ 轮，每轮传 $a/p$ 字节。流水并行是 $S$ 轮。80 层时 $p=2$ 为 320 轮，$p=4$ 为 960 轮，而 4 台设备的流水并行是 4 轮。（把 token id 交给其他 rank 的那一轮与 rank 0 的计算重叠，不延长关键路径。）

$$\text{TPOT}_{\text{TP}} \approx \frac{C}{p} + 4L(p-1)\Big(d + \frac{a}{pB}\Big) + \text{all-reduce 本地开销}$$

**张量并行仍有利的条件（近似）**：每轮代价 $d + a/(pB)$ 小于约 $C/(4Lp)$。mini 上 $p=2$ 约 0.60 ms，$p=4$ 约 0.30 ms。即只有同一交换机下、千兆以上的局域网才有利：千兆网的盈亏平衡时延是 0.54 ms（$p=2$）与 0.27 ms（$p=4$），百兆网上任何时延都不利。试点各档的预测 TPOT（mini，$p=2$）：局域网 0.285 s（优于流水并行的 0.391 s），同城 2.0 s，跨国 10 s，跨洲 33 s。

**传输项对平分速率的链路是理想值，不是预测值**：公式假设各 rank 同时发送，每条链路的两个方向并行传输、互不共享。引擎里各 rank 相位错开（prompt 先到 rank 0，之后没有任何全局同步），同一条上行链路上常有两条消息平分带宽，链路的两个方向轮流空闲，所以传输占主导时 prefill 最多约慢一倍。Q3 试跑（100/300 Mbit/s）的 TTFT 比公式高 29% 到 88%，2 台时差额在各时延下恒为 50.26 s；sim-engineer 去掉带宽共享后仿真回到公式值，剩余的 0.17 s（2 台）和 0.25 s（4 台）是公式没有计入的初始 prompt 分发（$(1-1/p)$ 份 prompt 激活的一次传输）。时延 $\ge 5$ ms 时 TPOT 相差不到 0.5%。我在玩具例子上只见过 5% 到 40% 的偏差，低估了它，是 experimenter 的运行纠正的。时延项和计算项是准确的。**更正（2026-12-22）**：慢一倍不是真实现象，而是仿真里同方向的两条消息平分速率造成的。链路改为依次发送（fifo，一条真实连接的行为）后，sim-engineer 的 5 个设置里仿真首 token 是公式的 1.001 – 1.011 倍，平分时是 1.06 – 1.85 倍；每 token 时间两种方式相差不到 0.1%。所以上面的理想值就是 fifo 链路的预测值，R6 全部用 fifo。结论「跨地区张量并行不可用」两种算法下都成立。

**可检验预测**：张量并行的 TPOT 对 $d$ 的斜率是 $4L(p-1)$（$p=2$ 时为 320），是流水并行斜率 $S$ 的 160 倍；两条线在 $d \approx 0.5$ ms 处相交。

**函数**：`tp_sync_rounds`、`tp_step`、`tp_break_even_latency`。

**界面说明（英文）**：*There are two ways to split a model across devices. A pipeline gives each device a block of layers, so a token crosses the network once per device. Tensor parallelism splits every layer across all devices, so they must exchange data twice per layer: hundreds of network round trips per token instead of a handful. It is faster only when devices sit on the same local network (delay well under a millisecond). Over the internet it is much slower than a pipeline: with four small devices, about 13 times slower per token at 5 ms one-way delay, about 57 times at 30 ms and about 120 times at 100 ms; with two devices, about 5, 22 and 55 times.*

## 4. 与单机溢出（B1）的盈亏平衡

**B1 的耗时（已证明，引擎逐位一致）**：$\text{TPOT}_{B1} = C_1 + W_{\text{over}}/R + m\,\ell_R$，$m$ 是溢出张量个数，$\ell_R$ 是读入路由的时延。prefill 是一步，所以 TTFT 也只多付一次 $W_{\text{over}}/R$。

**盈亏平衡（已证明的精确式）**：同类设备、各跳时延同为 $d$ 时，流水并行一步的耗时是 $d$ 的一次函数，斜率为跳数 $S$。记 $T_{\text{PP}}(0)$ 为时延取 0 时的耗时（含 $S-1$ 次激活传输、一次 4 字节回传，以及独显主机每跳两段 PCIe 中转），则协同更快当且仅当

$$d < d^\ast = \frac{T_{B1} - T_{\text{PP}}(0)}{S}$$

对统一内存设备展开为 $d^\ast = \big[K - ((S-1)\,a + 4)/B\big]/S$，$K = W_{\text{over}}/R + m\,\ell_R$。这个式子对 TPOT 和 TTFT 都成立（TTFT 用两边 prefill 的耗时，B1 的 prefill 含每个溢出张量一次重读及其启动开销）。函数：`break_even_latency_exact`。

**原先的写法是近似**：$d^\ast \approx K/S - a/B$ 把激活传输算成了 $S$ 次，并漏了回传和 PCIe 中转（reviewer 指出）。它偏低 $(a-4)/(SB)$ 加中转项，下表的数值偏差不超过 0.7 ms（精确值依次为 2757.0 / 1377.8 / 688.3 ms 和 412.3 / 205.5 / 102.1 ms），所以表不改。函数 `break_even_latency_vs_spill` 保留并标为近似。

**TTFT 的盈亏平衡不同于 TPOT**：prompt 256 时，4 台 gpu_desktop 的 TTFT 在任何时延下都不如一台台式机经 PCIe 重读（$d^\ast = -45$ ms），8 台是 $-191$ ms；2 台是 245 ms。mini 对 SSD 重读则是 2590 / 1127 / 396 ms（$S = 2/4/8$）。协同在每 token 时间上占优的地方，首 token 不一定占优。数值见 `docs/theory/supplement_predictions.txt`。

试点参数（溢出 16.51 GB，134 个张量）：

| 基线 | 每 token 重读 | B1 的 TPOT | $d^\ast$（$S=2/4/8$） |
|---|---|---|---|
| mini，SSD 3 GB/s | 5.52 s | 5.91 s（0.17 token/s） | 2756 / 1378 / 688 ms |
| gpu_desktop，主机内存经 PCIe 20 GB/s | 0.83 s | 0.93 s（1.08 token/s） | 412 / 205 / 102 ms |

所以对统一内存的小设备，4 台协同在任何现实的互联网时延下都比 SSD 溢出快 7 到 15 倍（局域网 15 倍，跨洲 100 ms 时 7 倍）；对带独显和大主机内存的台式机，优势小得多：4 台、跨洲时延下只快 1.8 倍，8 台时在 102 ms 打平。

**单机内存扫描（B1c，已证明）**：可用内存 16 / 24 / 32 / 48 GB 时，mini 的 TPOT 为 8.58 / 5.91 / 3.24 / 0.39 s，gpu_desktop 为 1.33 / 0.93 / 0.53 / 0.10 s；48 GB 时没有溢出，单机等于网络免费时的上限，协同不再有单请求速度上的收益。

**更强的单机基线（B1d，负责人已采纳）**：B1 假设溢出的权重每个 token 都要重新搬进设备内存。对「独显加主机内存」的机器，更强的做法是让 CPU 直接在主机内存里算溢出的层，不搬运：耗时约 $W_{\text{fit}}/M_{\text{gpu}} + W_{\text{over}}/M_{\text{ram}}$，试点参数下约 $0.055 + 0.33 = 0.39$ s，比 B1（0.93 s）快一倍多，对 4 台 gpu_desktop 的盈亏平衡时延从 205 ms 降到约 70 ms。它就是同一主机内 GPU、CPU 两个 stage 的流水，预测用 `pipeline_step`，把 CPU 写成一个 `Dev(cpu_flops, host_memory_Bps, launch_s)`，两个 stage 之间是 PCIe 那一跳。CPU 受算力限制的判据同第 2 节：$n_b = F_{\text{cpu}} e_w/(2M_{\text{ram}})$，1 TFLOP/s、50 GB/s 时为 5.6，所以 decode 仍受内存带宽限制，prefill 在 CPU 上会很慢，prompt 应当留在 GPU 侧先算。对 SSD 溢出的统一内存设备没有这种更强的做法，结论不受影响。完整的预测（TTFT 随 CPU 算力的变化、盈亏平衡时延）见第 12 节。

**可检验预测**：B1 的 TPOT 与网络无关；流水并行的 TPOT 线与 B1 水平线的交点在上表的 $d^\ast$。

**函数**：`spill_plan`、`spill_step`、`break_even_latency_vs_spill`。

**界面说明（英文）**：*A single small device can still run a model that does not fit in its memory, by re-reading the part that does not fit from disk for every token. That costs seconds per token. Passing the work to other devices over the internet costs tens to hundreds of milliseconds per hop, so for small unified-memory devices the group wins by a wide margin at any realistic network delay. A desktop with a graphics card and plenty of ordinary memory is a much stronger loner, and the group only clearly wins when the network delay is modest.*

## 5. 多个请求同时在途

**假设**：$N$ 个请求在环上循环（每个请求拿到 token 后立刻开始下一步）；每个 stage 是单服务台，耗时确定；一次 stage 访问整段服务完再换下一个请求；跳是纯时延（`network_mode="fluid"`，且传输互不重叠）。记 $T_0=\sum_s C_s+\sum_j D_j$ 为单请求周期，$C_{\max}=\max_s C_s$。

**结果（已证明，max-plus 周期解；独立的玩具排队仿真和引擎小例子都吻合）**：

$$X(N) = \min\!\Big(\frac{N}{T_0},\ \frac{1}{C_{\max}}\Big)\ \text{token/s},\qquad \text{TPOT}(N) = \max(T_0,\ N\,C_{\max}),\qquad N^\ast = \frac{T_0}{C_{\max}}$$

- 总吞吐上界 $1/C_{\max}$ 由最慢的 stage 决定。均分时 $C_{\max}=C/S$，上界是 $S/C \approx S\,M/W$：**随设备数线性增长，且与时延无关**。
- 填满流水线需要 $N^\ast = S(1 + D/C)$ 个在途请求：时延越大需要越多请求才填满。
- 单请求的代价：$N \le N^\ast$ 时 TPOT 不变（等于 $T_0$）；超过后按 $N\,C_{\max}$ 线性变慢，总吞吐不再增加。

试点预测（mini ×4，上限 10.24 token/s）：局域网 $N^\ast=4.0$，同城 4.2，跨国 5.3，跨洲 8.2；跨洲时 $N=1,2,4,8,16$ 的总吞吐为 1.25、2.50、5.01、10.02、10.24 token/s。

**设备快慢不一（已证明，与穷举一致）**：
- 吞吐最优：最小化 $\max_s L_s c_s$。最优解使所有未触及内存上限的设备 $L_s c_s$ 相等，即 $L_s \propto 1/c_s$（受内存带宽限制时 $\propto M_s$），此时 $X_{\max} = \sum_s (1/c_s)/L$：**各设备的速度相加**。触及内存上限的设备取上限，其余重新按比例分。太慢的设备分到 0 层，应当不参加。
- 单请求时延最优：最小化 $\sum_s L_s c_s$ 加跳数代价。从最快的设备开始装满，用尽量少的设备。
- 两个目标冲突。mixed4（gpu_desktop、mini、mini、laptop）：吞吐最优切分 (45, 14, 14, 7)，上限 14.6 token/s，是均分（6.2 token/s）的 2.4 倍；单请求最优是 (45, 33, 1, 1)，实际上应当只用前两台。

**结果取决于调度策略（近似，引擎小例子吻合；experimenter 在 8 层探针上独立观察到同样的差别）**：引擎按算子调度，同时等在一台设备上的几个请求的算子会交替执行。
- `scheduler="fifo"`（默认）：先就绪的算子先做。同时出发的请求起初几乎一起离开每个 stage，但每过一个 stage 大约拉开一个算子的时间，长期收敛到上面的稳态；最初几个 token 的 TPOT 介于 $T_0$ 与 $N\sum_s C_s + D$ 之间。decode 步数少时，测到的吞吐会略低于稳态公式。
- `scheduler="critical_rank"`：总是先做剩余工作最多的请求，等于让所有请求齐头并进，这一团永远不散。稳态是 $\text{TPOT} = N\sum_s C_s + D$，总吞吐 $N/(N\sum_s C_s + D)$，随 $N$ 趋于 $1/\sum_s C_s$，即单台设备的水平，流水并行的并发收益完全消失（`clumped_pipeline`，小例子里与引擎相差 1% 以内）。

所以 Q4 的吞吐结论必须注明调度策略；用 `critical_rank` 得到的「吞吐不随设备数增长」是调度的后果，不是协同推理的性质。按 stage 合并算子（`fuse_stages`）让一次 stage 访问成为一个算子，这时 FIFO 就是「按 stage 访问 FIFO」，稳态公式成立。但它**不是**从第一个 token 起就适用（reviewer 的反例：两段流水线、每段 prefill 3 s、decode 1 s、两个请求，首个请求的 token 在 6、10、12 s）：先到的请求的 decode 步要排在后到请求的 prefill 后面，所以有一段启动阶段；结束时先完成的请求退出，剩下的反而变快。两头各要丢弃多少个 token 间隔见第 11 节。另外 $N^\ast$ 不是整数时，真正填满需要 $\lceil N^\ast\rceil$ 个请求（mini ×4 四档网络依次为 5、5、6、9）。

**prefill 阻塞（近似）**：没有抢占和 batching，一个新请求的 prefill 会占住每个 stage $C_{\text{pre},s}$（mini ×4、prompt 256 时每个 stage 约 1.8 s，512 时 3.6 s），在途请求的某个 token 间隔会多出这么久。新请求到达率乘以 prefill 总计算时间（256 时约 7 s）超过 5% 时，p95 的 token 间隔由它决定。

**batching 是没有被仿真的最大杠杆（近似）**：同一 stage 内把 $b$ 个请求合成一批，权重只读一次，耗时约 $\max(w/M,\ b\cdot 2P/F)$，在 $b \lesssim n_b$ 之前几乎不变。mini ×4、跨国时延下，$b=8$ 时 TPOT 从 0.515 s 升到 0.557 s，而流水线吞吐上限从 10.2 升到约 79 token/s。引擎没有动态 batching，但 `TransformerConfig.batch` 可以表达同步推进的静态批。

**可检验预测**：稳态总吞吐对 $N$ 是折线，在 $N^\ast$ 处由斜率 $1/T_0$ 转为水平；时延只移动拐点，不改变平台高度。测量时用 decode 稳态的 $N/\overline{\text{TPOT}}$，不要用 `output_tokens_per_s`（它把 prefill 和启动瞬态都算了进去）。

**函数**：`closed_pipeline`、`clumped_pipeline`（瞬态上端）、`throughput_split`、`latency_split`、`pipeline_step(..., batch=b)`。

**界面说明（英文）**：*While one request is being worked on by one device, the other devices are idle and can serve other requests. So the total number of tokens the group produces per second grows in proportion to the number of devices, and network delay does not reduce it: delay only means more requests must be in progress at once to keep every device busy. Each individual request is no slower until the pipeline is full; beyond that point every extra request makes all of them slower without raising the total. This is the sense in which sharing compute resembles sharing bandwidth in a torrent: it adds capacity, not speed.*

## 6. 不稳定

### 6a. 带宽为 Markov 过程

**模型**：一跳的容量是连续时间有限状态 Markov 链，与 `models.network.markov_capacity` 同分布。两状态情形：通（容量 $B$）以速率 $\lambda$ 断开，断（容量 0）以速率 $\mu$ 恢复，$\pi_{\text{off}}=\lambda/(\lambda+\mu)$。时延固定不变（仿真器没有时延抖动）。

**单次传输（已证明）**：从通状态开始传 $a$ 字节，$T = a/B + \sum_{i=1}^{K} D_i$，$K\sim\text{Poisson}(\lambda a/B)$，$D_i\sim\text{Exp}(\mu)$，所以 $\mathbb{E}T = (a/B)(1+\lambda/\mu)$，$\text{Var}\,T = 2\lambda a/(B\mu^2)$。一般的多状态链用 `markov_transfer_mean`（解首达时均值的线性常微分方程，零容量状态代数消去）。

**何时可以用平均容量近似**：只有当一次传输跨越很多个通断周期，即 $a/B \gg 1/\lambda + 1/\mu$。decode 每跳 $a/B$ 只有 1 到 3 ms，远小于任何现实的状态驻留时间，平均容量近似会把断连的影响低估几个数量级。这时正确的图像是：token 到达这一跳时，链路要么通（耗时 $a/B$），要么断（再等一个 $\text{Exp}(\mu)$）。带零容量状态时还要注意：均值由罕见的长断连主导，切换再慢也不会收敛到 $a/c_{\text{初始}}$（自检 A4）。

**TPOT 均值**：上一个 token 通过这一跳时链路一定是通的，所以下一个 token 到达时它处于断状态的概率是 $q_h = \pi_{\text{off},h}\big(1-\mathbb{E}e^{-(\lambda_h+\mu_h)G_h}\big)$，$G_h$ 是两次到达之间的间隔。

$$\mathbb{E}[\text{TPOT}] = T_0 + \sum_h \frac{q_h + \lambda_h a/B_h}{\mu_h}$$

只有一跳波动时 $G = T_0 - a/B$，结果**已证明**；多跳时 $G_h$ 还包含其他跳的等待，按相互独立处理，是**近似**（抽象模型的 Monte Carlo 误差在 3% 以内）。两个极限：断连远长于 $T_0$ 时 $\mathbb{E}[\text{TPOT}] \to T_0(1+\sum_h\lambda_h/\mu_h)$，即请求只在所有链路都通的时间里前进；断连远短于 $T_0$ 时 $\to T_0 + \sum_h \pi_{\text{off},h}/\mu_h$。

**尾部（近似）**：
- 单个 token 间隔：$\Pr(\text{ITL} > T_0 + x) \approx \sum_h q_h e^{-\mu_h x}$。所以当 $\sum_h q_h < 1-p$ 时，$p$ 分位数就是 $T_0$，看不出断连；超过后分位数跳到「秒」量级。
- 一个请求的 TPOT（$m$ 个 token 的平均）：等待次数近似 Poisson，均值 $m\sum_h(q_h+\lambda_h a/B_h)$，每次 $\text{Exp}(\mu)$。$m$ 越大越集中到均值。

**平稳起点下的 TTFT（已证明）**：各跳初始状态按平稳分布抽取、相互独立时，请求第一次到达某一跳时它处于断状态的概率就是 $\pi_{\text{off},h}$，所以 $\mathbb{E}[\text{TTFT}] = \text{TTFT}_0 + \sum_h (\pi_{\text{off},h} + \lambda_h x^{\text{pre}}_h)/\mu_h$，$x^{\text{pre}}_h$ 是 prefill 在这一跳的传输时间（回传那一跳是 4 字节）。decode 阶段的公式不变，因为上一步通过时链路一定是通的。

**每个请求最长的 token 间隔**：
- 全程不等待的概率（已证明，条件是 prefill 通过时各跳为通）：$\Pr = \prod_h \big[(1-q^0_h)\,e^{-\lambda_h a/B_h}\big]^m$，$q^0_h = \pi_{\text{off},h}(1-e^{-(\lambda_h+\mu_h)(T_0 - a/B_h)})$。没有等待时最长间隔就是 $T_0$。
- 分布（近似，各次等待视为独立）：$\Pr(\text{最长间隔} \le T_0 + x) \approx \prod_h (1 - s_h e^{-\mu_h x})^m$，$s_h = q_h + \lambda_h a/B_h$。对抽象模型的 Monte Carlo，均值和 p95 的误差在 10% 以内。

示例（mini ×4、跨国 30 ms、prompt 256、64 token 的请求，$T_0=0.514$ s，无断连的 TTFT 为 8.21 s）：

| 每跳的断连 | TTFT 均值 | TPOT 均值 | TPOT 的 p95（按请求） | token 间隔 p99 | 最长间隔 均值 / p95 | 全程不等待的概率 |
|---|---|---|---|---|---|---|
| 平均每 60 s 断 2 s | 8.50 s | 0.576 s | 0.70 s | 2.8 s | 3.2 / 7.8 s | 0.15 |
| 平均每 600 s 断 10 s | 8.88 s | 0.548 s | 0.75 s | 0.51 s | 2.6 / 15 s | 0.81 |

两种情形的断连时间占比相近（3.2% 与 1.6%），平均 TPOT 也相近，但体验不同：前者 85% 的请求至少卡一次，每次几秒；后者 81% 的请求完全不受影响，但倒霉的那 5% 会卡 15 秒以上。

**仿真语义上要注意的三点**：`markov_capacity` 在 $t=0$ 固定从 `initial_state` 开始，要得到平稳起点须由实验脚本按平稳分布抽取 `initial_state`（实验方案已这样定；`stationary(rates)` 给出该分布）；轨迹只生成到 `horizon_s`，之后容量冻结在最后一个状态，冻结在 0 时运行以 NO_PROGRESS 结束，所以 `horizon_s` 必须大于运行时长；过程挂在 `d{i}/up` 上只影响从设备 $i$ 发出的那一跳。

**可检验预测**：固定 $\pi_{\text{off}}$，把断连从「短而频繁」变成「长而稀少」，平均 TPOT 几乎不变，而请求级 p95 上升、token 间隔 p99 先升后落回 $T_0$。

**函数**：`onoff_transfer_moments`、`markov_transfer_mean`、`onoff_ttft_mean`、`onoff_stall_probabilities`、`onoff_tpot_mean`、`onoff_tpot_quantile`、`onoff_itl_quantile`、`onoff_p_no_stall`、`onoff_longest_gap_mean`、`onoff_longest_gap_quantile`；一般多状态链用 `simulate_markov_request`（抽象模型的 Monte Carlo，不是引擎，可带 prefill 和平稳起点）。

**界面说明（英文）**：*The message passed between devices for each token is tiny, so a slower link barely matters; what matters is whether the link is up at the moment the token arrives. If it is down, the token waits for it to come back, and every device behind it waits too. Average bandwidth is therefore the wrong number to look at: short dropouts on any one hop stall the whole chain. Rare long dropouts hurt the unluckiest requests most; frequent short ones slow everyone a little.*

### 6b. 设备退出（不进入仿真器，以下是回答它的唯一依据）

**假设**（任何一条不成立，结论都要重算）：
- C1 链上 $S$ 台设备各自独立地以恒定速率 $\nu$ 退出（会话时长服从指数分布，均值 $1/\nu$）。退出的设备经过恢复时间 $T_{\text{rec}}$ 后由一台同样速度、已装好这段权重的备用设备顶替，备用设备同样会退出。于是链的中断是速率 $\Lambda = S\nu$ 的 Poisson 过程。
- C2 退出只丢失该设备上的 KV。已经生成的 token 在客户端保留，不重新生成。
- C3 重建 KV 要对当前上下文重新 prefill，耗时 $\beta\,T_{\text{pre}}$：没有缓存时整条链重算，$\beta=1$；若上游保存了各 stage 的输入激活（每 token 16 KB），只需重算退出的那一段，$\beta \approx L_s/L$。$T_{\text{pre}}$ 取仿真测得的 TTFT（忽略上下文增长）。
- C4 重建期间再有设备退出，重建从头开始。退出瞬间在途的那个 token 作废，平均损失 $T_0/2$。
- C5 单个请求，不与其他请求争用设备；$T_{\text{rec}}$ 不含下载权重的时间。

**结果**：记 $y = T_{\text{rec}} + \beta T_{\text{pre}}$ 为一次重建（重建期间再有设备退出则从头开始），$t = T_0$ 为一个 token 的时间，生成 $m$ 个 token 的无故障时长 $R_0 = T_{\text{pre}} + m T_0$。

$$\Pr(\text{全程无中断}) = e^{-\Lambda R_0}\quad(\text{在 C1 下精确}),\qquad \mathbb{E}[\text{一个 token}] = e^{\Lambda y}\,\frac{e^{\Lambda t}-1}{\Lambda}\quad(\text{在 C1–C5、}y\text{ 固定时精确})$$

- 中断概率是精确的。期望时间的式子对「所述情景」精确（reviewer 给出，Monte Carlo 吻合到 0.1%）；我原先写的 $t\,e^{\Lambda(y+t/2)}$ 只是它的二阶近似，误标成了已证明，代码已换成精确式，数值差别在第 7 位。
- **有效吞吐比是近似，而且是情景推算，不是预测**。$\eta = R_0/\mathbb{E}[\text{完成时间}] \approx e^{-\Lambda r}$，$r = y + t/2$。它把一个假设的恢复流程当成事实，以下假设都偏乐观：
  1. 备用设备 $T_{\text{rec}} = 10$ s 内就位并已持有权重（没有热备时是分钟级，见下）。
  2. 重建时间取 TTFT，忽略上下文已经变长。按上下文成比例放大后（`churn_completion(..., prompt_length=)`，近似），越靠后的退出越贵：256 个 token 的回答末尾，停顿从 19 s 升到 27 s。
  3. $\beta = 1/S$ 假设上游保存了本 stage 的全部输入激活并能立即取回。实际要保存每条序列每 token 16 KB，并把 $n \times 16$ KB 传给新设备（100 Mbit/s 下每 1000 token 约 1.3 s），重建还要新设备重算这一段。
  4. 单个请求独占设备；多请求时一台设备退出会同时打断所有在途请求。
- $r$ 是期望意义上的代价，不是一次停顿的固定长度：重建中途再有设备退出时停顿更长。

决定结果的无量纲数是 $\Lambda r = S \times (\text{一次重建的时间}) / (\text{单台设备的平均在线时长})$。情景推算（mini ×4、30 ms、prompt 256、生成 256 个 token），给区间而不是单值：下端是「整链重算、计入上下文增长」，上端是「只重算一段、忽略增长」。

| 平均在线时长 | 全程无中断的概率（精确） | 有效吞吐比，备用设备 10 s 就位 | 备用设备 60 s 就位 | 每次退出的停顿 |
|---|---|---|---|---|
| 10 分钟 | 0.39 | 0.86 – 0.92 | 0.62 – 0.66 | 12 – 27 s（60 s 就位时 62 – 77 s） |
| 1 小时 | 0.86 | 0.976 – 0.986 | 0.92 – 0.93 | 同上 |
| 10 小时 | 0.985 | 0.998 – 0.999 | 0.992 – 0.993 | 同上 |

平均吞吐的损失不大，用户感受到的是停顿：在线时长 10 分钟时，六成的请求中途至少停一次，每次十几秒到一分多钟，主要取决于备用设备多久就位。

**没有备用设备时**：新设备要先拿到自己那段权重。38.5 GB 分给 4 台，每台 9.6 GB，100 Mbit/s 下载要 13 分钟，从本地 SSD 读只要 3 s。所以「备用设备已持有权重」是 C1 里最强的假设。

**冗余副本与编码计算（猜想）**：每个 stage 放两份并同步 KV，stage 级的丢失速率从 $\nu$ 降到约 $2\nu^2 T_{\text{rep}}$，代价是同样的吞吐需要两倍设备。按吞吐算，只有 $\Lambda r \gtrsim 1$（设备平均在线时长短于 $S\,r$，约 1 到 2 分钟）时才划算；在此之前，保存上游激活（把 $\beta$ 从 1 降到 $1/S$）便宜得多。丢失的是状态（KV）而不是某次计算的结果，所以编码计算不对症，不建议作为后续方向。若会话时长是重尾分布，已经在线很久的设备剩余寿命更长，指数假设偏保守，优先选在线久的设备会更好；这一点没有量化。

**函数**：`p_uninterrupted`、`restart_time`、`churn_completion`（输入仿真测得的 TTFT、TPOT）。

**界面说明（英文）**：*This part is a calculation, not a simulation. If a device leaves in the middle of an answer, the tokens already produced are kept, but the working memory that device held is lost and has to be rebuilt by re-reading the conversation so far, which takes about as long as the wait for the first token. What matters is how that rebuild time compares with how long devices typically stay online, multiplied by the number of devices in the chain. With devices that stay for hours the loss is negligible. With devices that come and go every few minutes, most answers freeze for tens of seconds at least once.*

## 7. torrent 类比在哪里成立

| 性质 | 文件分片（torrent） | 协同推理（本模型） | 状态 |
|---|---|---|---|
| 总容量随参与者增长 | 是 | 是：吞吐上界 $\sum_s (1/c_s)/L$，各设备速度相加 | 已证明 |
| 时延不影响总容量 | 是 | 是：只把填满流水线所需的在途请求数提高到 $S(1+D/C)$ | 已证明 |
| 单个任务随参与者变快 | 是：分片可并行下载 | **否**：单请求 TPOT 不低于 $W/\max_s M_s$，再加 $S$ 跳时延 | 已证明 |
| 对时延不敏感 | 是 | **否**：每个 token 付 $\sum_j d_j$，$d > 1/(rS)$ 时速率 $r$ 不可能 | 已证明 |
| 顺序无关 | 是 | **否**：层有严格先后，一跳断开整条链停下 | 已证明 |
| 参与者退出的代价 | 只丢那一片 | 丢 KV 状态，重建约等于一次 TTFT | C1–C5 下已证明 |
| 加入的代价 | 无 | 先下载 $W_s$ 的权重，百兆网约十几分钟 | 量纲估计 |

## 8. 预测值与测量量的对应（给 experimenter）

| 研究问题 | 预测函数 | 仿真测量量 | 扫描变量与预期形状 | 容差 |
|---|---|---|---|---|
| Q1/Q3 | `pipeline_request(...)["ttft_s"]`、`["tpot_s"]` | `llm_metrics` 的 `ttft_s`、`tpot_s` | TPOT 对 $d$ 是斜率 $S$ 的直线 | 确定性场景 $10^{-6}$ 相对误差 |
| Q3 分解 | `pipeline_step` 的 `launch_s + compute_s`、`latency_s`、`transfer_s` | timeline 中 compute 活动的时长之和；transfer 活动的 `setup_s` 之和；transfer 时长减 `setup_s` | 三项之和等于 TPOT | 同上 |
| Q1 上限 | `weight_read_floor`、`tpot_bounds` | TPOT | 任何点都不低于它 | 严格不等式 |
| Q3 张量并行 | `tp_step(...).total_s`（传输项是理想值） | 同上 | 斜率 $4L(p-1)$ | 时延主导时 $10^{-3}$；传输主导时引擎的 prefill 最多约慢一倍 |
| Q2 | `spill_step`、`break_even_latency_vs_spill` | B1 的 `tpot_s`；两条线的交点 | B1 水平，交点在 $d^\ast$ | $10^{-6}$ |
| Q4 | `closed_pipeline`（FIFO 或按 stage 合并算子）、`clumped_pipeline`（critical_rank） | 稳态 $N/\overline{\text{TPOT}}$ 与各请求 TPOT | 折线，拐点 $N^\ast$；critical_rank 下趋于单机水平 | 稳态 3%；FIFO 的启动瞬态不适用 |
| Q4 不均匀 | `throughput_split` | 同上 | 按比例切分的平台高于均分 | 同上 |
| Q5 网络 | `onoff_ttft_mean`、`onoff_tpot_mean`、`onoff_tpot_quantile`、`onoff_longest_gap_mean`、`onoff_longest_gap_quantile`、`onoff_p_no_stall` | 各 seed 的 `ttft_s`、`tpot_s`、`longest_gap_s` 的均值与 p95；`longest_gap_s` 等于无断连值的 seed 所占比例 | 见 6a | 均值 3%，分位数 10%（对抽象模型的 Monte Carlo）；100 个 seed 时 p95 自身的抽样误差更大 |
| Q5 退出 | `churn_completion(ttft, tpot, ...)` | 无（解析） | 输入用仿真测得的 TTFT、TPOT | 不适用 |

`from_scenario(devices)` 把 `experiments.scenarios.Device` 映射成预测函数的输入，自检 B1–B4 用它对过引擎。

多请求实验需要注意：
1. 用 `network_mode="fluid"`。`exclusive` 下一次传输在时延期间独占链路，吞吐上界会变成 $1/(d + a/B)$，这是模型的副作用。
2. 广域 channel 的 `resource_demands` 不要包含设备的内存带宽资源（现在的生成器没有包含，正确）。否则传输在途的整个时延期间，两端设备都不能计算。
3. 不要用 `critical_rank` 来回答 Q4。用 FIFO 加按 stage 合并的算子，并按第 11 节丢弃启动和收尾阶段：稳态 TPOT 取每个请求 token 间隔的中位数，不要用整段平均的 `tpot_s`。
4. 随机链路的 `horizon_s` 要大于运行时长。

## 9. 最可能与仿真不一致的地方

1. **多请求的调度**（第 5 节）。FIFO 下同时出发的请求起初成团，短运行测到的吞吐略低于稳态公式；`critical_rank` 下永远成团，吞吐停在单机水平。偏差的方向和大小取决于调度策略，不是模型参数。
2. **有独显的主机**。激活要经过 PCIe 两段中转，每跳多两次 5 µs 时延和两次传输；`from_scenario` 已计入，但设备参数或路由一变就要重新核对。
3. **张量并行的传输项**（第 3 节），以及任何多条传输同时共享一条上行链路的场景：公式按不共享计算。
4. **随机链路的多跳近似与起始状态**（6a），以及 prefill 的大传输（8.4 MB）恰好跨越状态切换时，应当用 `markov_transfer_mean` 而不是两状态的小消息近似。
5. **上下文增长**。TPOT 随上下文缓慢上升（每 1000 token 约 3 ms），公式已逐步计入；用单一上下文长度的闭式会有千分之几的偏差。
6. **层数不整除或设备内存不足**时的切分，以及 B1 的 first-fit 溢出顺序：预测照搬了 `experiments/workloads.py` 当前的规则，规则一改就不再一致。

模型本身没有覆盖、因而理论和仿真都答不了的：丢包与重传、动态 batching、抢占、prefill 分块流水、KV 迁移、真实设备的校准。

## 10. 自检记录

`uv run python docs/theory/check_predictions.py`，2026-12-19 运行（加入平稳起点、最长间隔和 critical_rank 的检查之后又完整运行一次），全部通过，约 2.5 分钟。
- A 部分（不用引擎）：闭式与逐算子求和一致；带宽无限、单设备、$p=1$ 的极限；多请求公式对独立的玩具排队仿真；切分最优性对穷举（30 个随机例）；Markov 链路的均值、方差对 Monte Carlo，一般链的常微分方程解对闭式和 Monte Carlo，冻结与快切换两个极限；多跳 TPOT 的均值和分位数对抽象模型的 Monte Carlo；设备退出公式对 Monte Carlo。
- B 部分（引擎，小模型和虚构设备，故意不用研究场景）：流水并行单请求的 TTFT、TPOT 在均分与不均分下逐位一致；张量并行 $p=2,3,4$ 在时延主导时吻合到 $10^{-4}$；单机溢出逐位一致；多请求在 FIFO 与按 stage 访问 FIFO 下的稳态吻合到 3% 以内，在 critical_rank 下与成团公式吻合到 2% 以内；确定性断连轨迹下的等待时间逐位一致。

自检和 experimenter 的探针改正过的四处初稿错误：张量并行每 token 多算了一轮交接；曾把 FIFO 下的成团误判为稳态，后又漏掉了 critical_rank 下成团确实是稳态（experimenter 指出）；多跳断连的均值曾直接用平均间隔，高估约 9%；全程不等待的概率曾用平均等待概率计算，低估约 20%。没有做的：没有在 70B 规模上运行引擎；没有用引擎验证随机链路的分布（只验证了确定性断连的语义）；两张数值表中多请求、不稳定和设备退出部分的数没有与任何研究结果比较过。

2026-12-19 加入 B 组之后再次完整运行：115 项通过，0 项失败（约 3 分钟）。新增 A7（合并粒度不长于逐算子；批大小拐点处两项相等；大批趋于算力上限；reviewer 的两段流水线反例 6、10、12 s；回放的 TTFT 不低于闭式；各 stage 相等时两头丢弃的间隔数不超过 $\min(N-1,8)$，600 组随机参数；切分不优于副本，400 组随机参数；设备数与子集选择）、B6（引擎，合并算子加批加多请求：四种玩具配置下每个 token 时刻与回放相等到 $10^{-9}$，含传输重叠和设备不相同；40 步运行的间隔中位数等于稳态 TPOT）、B7（引擎，逐算子粒度带批：流水并行和 SSD 重读的 TTFT、TPOT 逐位一致）。初稿中被自检推翻的一条：曾猜想「丢弃的间隔数不超过 $N$」对任意设备成立，随机的不等 stage 例子里有收敛很慢的反例，已改为只对各 stage 相等的情形成立。

2026-12-19 加入 C 组之后再次完整运行：169 项通过，0 项失败。新增 A9（时延波动的精确递推对 Monte Carlo、冻结与快切换两个极限；断连的等待时间对暴力仿真、单设备时等于闭式；标签阈值 293 和 276；数值表抽查两格）、B8（引擎，研究自己的三类随机事件：每个 token 时刻与重放相等）、B9（引擎的内存峰值对 `working_bytes`）。至此「没有用引擎验证随机链路」这一条只对 70B 规模仍然成立。

2026-12-19 按 reviewer 的四条意见修改第 11 节之后再次完整运行：174 项通过，0 项失败。新增 A10（含 prompt 的总吞吐公式对回放；设备不相同时切分的稳态吞吐不超过各跑一份副本，2000 组随机参数；TPOT 的反例）。总吞吐公式的误差初稿写成 1% 以内，自检测得最大 1.3%，已改。

2026-12-19 加入 `hybrid_round` 之后再次完整运行：177 项通过，0 项失败。新增 B10（70B、批 3 的引擎运行：TTFT、总吞吐、显存峰值）。修正单批内存公式后再次完整运行：179 项通过，0 项失败。新增 B11（70B 台式机重读时的显存峰值，两种情形逐字节相等）。加入第 14 节之后再次完整运行：193 项通过，0 项失败。新增 A11（反转点闭式）和 B12（引擎，单机混合做法和其他总线、主存速度）。

2026-12-19 更正混合做法的显存公式之后再次完整运行：199 项通过，0 项失败，约 8 分钟（机器负载高）。B12 新增三种负载的显存峰值。

## 11. 静态批与多批在途（B 组，Q4）

写于 Q4 正式运行之前。对象是 `TransformerConfig(fuse_stages=True, batch=b, microbatches=N)`、`scheduler="fifo"`、`network_mode="fluid"`：$N$ 批请求在时刻 0 同时到达，每批 $b$ 条序列同步推进。数值表：`docs/theory/batch_predictions.txt`，由 `uv run python docs/theory/predictions.py --table batch` 生成。

**符号**：$\phi$、$\beta$ 为一层处理一条序列一个 token 的 FLOP 数和激活加 KV 读写字节数（`stage_work`，70B、上下文 272 时 $\phi = 1.72\times10^9$，$\beta = 1.5$ MB）；$w$ 为一层的权重字节数；$L_s$ 为 stage $s$ 的层数；$n_p$ 为 prompt 长度。

### 11.1 合并粒度下一步的耗时（已证明，就是 `fuse_stages` 的计费规则）

$$C_s(b, n) = \ell + \max\!\Big(\frac{b\,n\,L_s\,\phi}{F_s},\ \frac{L_s\,(w + b\,n\,\beta)}{M_s}\Big)$$

$n=1$ 是 decode，$n=n_p$ 是 prefill。它不大于逐算子粒度的耗时（先求和再取最大），70B 上小 0.4% 到 3%。回传的 token 是 $4b$ 字节。函数：`stage_work`、`fused_step`。

- **批大小的拐点（已证明）**：decode 在 $b < b_\times = w / (\phi M/F - \beta)$ 时受读权重限制，耗时几乎不随 $b$ 变；超过后受算力限制，耗时正比于 $b$。$b_\times$ 与模型大小、层数无关：mini 14.6，gpu_desktop 22.5，laptop 9.6，台式机 CPU 5.7（8B：16.4 / 27.0 / 10.3）。函数：`batch_crossover`。
- **吞吐对批大小是先线性后饱和**：流水线填满时每秒 token 数 $b / C_{\max}(b)$，$b < b_\times$ 时约为 $b\,S\,M/W$，之后趋于算力上限 $\sum_s F_s/(L\phi)$：70B 每台 mini 贡献 36 token/s（4 台 145），每台 gpu_desktop 218；8B 每台 mini 355。函数：`batched_ceiling`。
- **prefill 本来就受算力限制**（$n_p = 256 \gg b_\times$），所以批处理对 TTFT 没有任何好处：prefill 耗时正比于 $b$。
- **放得下吗**：KV 每条序列每层每 token 占 $2 k_w e$ 字节（70B 为 4096 B）。mini ×4（每台 20 层、上下文 288）每台还能放约 600 条序列，gpu_desktop ×2 约 100 条，所以表中 mini ×4 的格子都放得下；gpu_desktop ×2 的 8×16、16×8、16×16、32×4、32×8、32×16（批大小×批数）放不下，表中标 `*`，那些数只是不计内存的外推。单机重读基线预留的 2 GB 除了 KV 还要放下正在流入的最大权重张量（264 MB）和 prompt 的激活（每条序列 27 MB），所以只放得下 15 条序列（引擎证实），不是只按 KV 算的 21 条。合并算子不记 stage 内部的激活，prompt 256 时它不到 KV 的 1%。函数：`max_sequences`。

### 11.2 TTFT 随批大小和在途批数的变化

**结果（flow-shop 递推，已证明为下界；传输不重叠且没有 decode 步插队时取等）**：第 $i$ 批（$i = 0,\dots,N-1$）的

$$\text{TTFT}_i = \sum_s C_s(b, n_p) + \sum_j D_j(b, n_p) + i \cdot \max\!\Big(\max_s C_s(b, n_p),\ \frac{b\,n_p\,a}{B}\Big)$$

同类设备时约为 $b\,(N + S - 1)\,c_{\text{pre}} + $ 跳的时间，$c_{\text{pre}}$ 是一条序列的 prompt 在一个 stage 上的耗时（mini ×4 为 1.76 s，gpu_desktop ×2 为 0.59 s）。**TTFT 正比于 $b$，并随 $N$ 线性增加**：负责人试跑的 4 台 mini、30 ms、$b=8$、$N=1$ 是 64.5 s，公式给出 64.53 s。

**纯时延模型成立的边界**：把跳当作纯时延，要求同一条链路上相继的 prompt 传输不重叠，即 prompt 的传输时间短于最慢 stage 的 prompt 耗时，$n_p a/B < c_{\text{pre}}$（与 $b$ 无关）。prompt 256 时这要求上行带宽高于 19 Mbit/s（mini ×4）、57 Mbit/s（gpu_desktop ×2）、115 Mbit/s（gpu_desktop ×4，参考带宽 100 Mbit/s 不满足）。decode 的传输只有 16 KB×$b$，不会重叠。不满足时纯时延公式偏乐观，以回放为准。

精确值用逐事件回放 `burst_request`：每个 stage 一次服务一批，先就绪者先做，同一条链路上重叠的传输均分带宽。它在玩具配置上与引擎的每个 token 时刻相等到舍入误差（自检 B6，含传输重叠的情形）。闭式只是下界：先到的批的 decode 步会插到后到的 prompt 前面（参考点上多 1% 到 4%），链路成为瓶颈时（gpu_desktop ×4、100 Mbit/s 上行：prompt 传输 0.34 s 长于一个 stage 的 0.29 s）差别更大，这些情形以回放为准。函数：`burst_ttft`、`burst_request`、`batched_point`。

### 11.3 稳态吞吐、启动阶段和测量方法

**稳态（已证明，第 5 节的结论乘以 $b$）**：$X = b\,\min(N/T_0(b),\ 1/C_{\max}(b))$，$\text{TPOT} = \max(T_0(b),\ N C_{\max}(b))$。

**启动与收尾（各 stage 相等时：4000 组随机参数的回放无一例外；一般情形只有下面的上下界是已证明的）**：
- 先到的批拿到第一个 token 后，后面的 decode 步要等后到各批的 prompt 通过，所以它最初的几个 token 间隔约等于一个 prompt stage 的时间（mini ×4 为 $1.76\,b$ 秒），不是稳态 TPOT。
- 最后一批拿到第一个 token 之后不超过 1.5 个稳态周期，所有批都进入稳态。每批开头要丢弃的间隔数不超过 $\min(N-1,\ 8)$（$S \le 8$、$N \le 16$）。
- 收尾对称：第一批完成后在途批数减少，剩下的变快，每批末尾同样有不超过 $\min(N-1, 8)$ 个间隔偏短。
- 各 stage 耗时不相等时（混合设备、层数不整除），队列从次慢的 stage 挪到最慢的 stage 可以很慢，间隔在 $N C_{\text{次慢}}$ 与 $N C_{\max}$ 之间停留几十个 token。已证明的只有：任何间隔不小于 $T_0$，任何时段的吞吐不超过 $b/C_{\max}$。这类配置直接与回放逐 token 比较。

**给 experimenter 的测量规则**：decode 至少 32 步；每批的稳态 TPOT 取它全部 token 间隔的**中位数**（开头偏长的不超过 8 个、末尾偏短的不超过 8 个，中位数落在稳态段）；稳态吞吐取 $\sum_i b/\text{中位数}_i$。整段平均的 `tpot_s` 和 `output_tokens_per_s` 不能用：mini ×4、30 ms、$b=2$、$N=4$ 时稳态 TPOT 是 0.515 s，而 8 步的运行报告最慢一批 1.72 s，32 步 0.82 s，128 步 0.59 s，512 步才到 0.54 s。函数：`burst_window`（给出稳态时间窗）、`batched_point(...)["run_tpot_max_s"]`（预测一次有限步数的运行会报告什么）。

**长期运行时 prompt 也占算力（已证明的上界）**：每个请求要一次 prefill 和 $m$ 步 decode，最忙的 stage 每批要花 $C_{\text{pre}} + m\,C_{\text{dec}}$，所以长期吞吐不超过 $b\,m/(C_{\text{pre}} + m C_{\text{dec}})$。mini ×4、$b=4$：只算 decode 是 41 token/s，每个请求输出 256 个 token 时是 32，输出 64 个时是 19。而且每来一批新请求，每个 stage 被它的 prompt 占住 $1.76\,b$ 秒，所有在途请求都停这么久（引擎没有抢占，也不把 prompt 分块）。函数：`sustained_tokens_per_s`。

### 11.4 两项门槛都达标时的最大稳态吞吐（不含处理 prompt 的时间）

**本小节的吞吐只算稳态 decode，不含处理 prompt 的时间**；Q4 的主指标是含 prompt 的总吞吐，见 11.4b，两者的比较结论不同。定义：最慢一批的 TTFT 和稳态 TPOT 都在门槛内，在 $b \le 64$、$N \le 64$ 上穷举（`best_compliant`）。prompt 256，上/下行 100/300 Mbit/s。

| 配置（70B，除非注明） | 可交互（10 s，0.2 s），稳态 | 可忍受（30 s，1 s），稳态 |
|---|---|---|
| mini ×4，5 ms | 无 | $b=2,N=4$：19.3 token/s |
| mini ×4，30 ms | 无 | $b=2,N=4$：15.5 token/s |
| mini ×4，100 ms | 无 | $b=1,N=9$：10.4 token/s |
| mini ×2，30 ms | 无 | $b=2,N=3$：10.3 token/s |
| mini ×8，30 ms | 无 | $b=1,N=14$：20.7 token/s |
| gpu_desktop ×2，30 ms | $b=3,N=4$：61.7 token/s（TTFT 9.97 s，离门槛只有 0.03 s） | $b=11,N=3$：190 token/s |
| gpu_desktop ×4，30 ms | 无（单请求 TPOT 已是 0.22 s） | $b=5,N=10$：204 token/s |
| 一台 gpu_desktop，CPU 算 35 层 | 无 | $b=1,N=1$：2.5 token/s（TTFT 16.1 s） |
| 一台 gpu_desktop，经 PCIe 重读，保留 2 GB（逐算子，$N=1$） | 无 | $b=15$：16.1 token/s（TTFT 18.6 s，TPOT 0.930 s）；$b=16$ 放不下 |
| 同上，重新选保留区（留 2.94 GB，多重读 0.94 GB） | 无 | $b=24$：24.2 token/s（TTFT 29.3 s，TPOT 0.993 s） |
| 一台 gpu_desktop，GPU 算 prompt、CPU 算 35 层（逐算子） | 无 | $b=8,N=2$：16.4 token/s（TTFT 20.6 s，TPOT 0.976 s）；不可能超过 CPU 的算力上限 16.6 |
| 两台 gpu_desktop 各自独立 | 无 | 32.2 token/s（保留 2 GB）到 48.3 token/s（重新选保留区） |
| 一台 mini，从 SSD 重读 | 无 | 无（TPOT 5.9 s） |
| 8B 切分到 mini ×4，30 ms | $b=3,N=12$：216 token/s | $b=7,N=17$：662 token/s |
| 8B 四台 mini 各一份副本 | $4\times290 = 1160$ token/s | $4\times355 = 1418$ token/s |

读法：
- **限制吞吐的是 TTFT，不是 decode**。mini ×4 不设门槛的上限是 145 token/s，可忍受门槛下只剩 15.5，因为在途的序列总数被 $b(N+S-1)c_{\text{pre}} \le 30$ s 卡住（约 $b(N+3) \le 15$）。prompt 越短这个限制越松。
- **更正（负责人指出，引擎证实）**：本表第一版写「一台台式机经 PCIe 重读、$b=24$、25.4 token/s」，没有检查内存，那个点放不下。引擎在 70B 上的实测：保留 2 GB 时 $b=15$ 成功（峰值 23.93 GB），$b=16$ 因内存受阻而失败；把保留区放大到 2.93 GB 后 $b=24$ 成功，TTFT 29.274 s、TPOT 0.9929 s，与公式逐位一致。这两个点因此不是盲测。
- 4 台 mini 在可忍受门槛下的 15.5 token/s，与一台独显台式机独自运行相当或更低：台式机保留 2 GB 时 16.1，GPU 算 prompt、CPU 算溢出层时 16.4，重新选保留区时 24.2 token/s。需要保留的空间随输出变长：$b=24$ 在 32 步时是 2.94 GB，64 步时是 2.96 GB。（更正：公式原来漏了每个 decode 步的输入激活，每条序列每步 16 KB，它们从一开始就占着第一段设备的内存；experimenter 在 64 步、保留 2.93 GB 时因此受阻。各档的最优批大小和吞吐都没有变。）差距从「明显低于」变成「持平到低三分之一」，结论的方向没有变，但不能再说成 4 台 mini 明显不如一台台式机。这只对稳态吞吐成立；算上 prompt 后 4 台 mini 明显更低（11.4b）。
- 两台台式机协作是 190 token/s，各自独立是 32 到 48 token/s，稳态口径下协作高 4 到 6 倍（算上 prompt 后小得多，见 11.4b）；可交互门槛下协作是 61.7 token/s，各自独立无解。它仍是表中唯一在可交互门槛下能服务 70B 的配置。
- **内存约束（近似，按引擎的峰值校准）**：设备上的权重、正在流入的最大权重张量、全部序列的 KV 和当前批的激活之和不得超过可用内存。`working_bytes` 给出 KV 加激活：单批、逐算子时在 70B 台式机上等于引擎峰值（$b=1$ 到 24），多批在途时是偏保守的上估计。`best_compliant`、`spill_best_compliant` 已把它作为硬约束；表中各流水线行的占用最高是 gpu_desktop ×2、$b=11$、$N=3$ 的 87%（逐算子估计 91%），其余协作行不超过 84%；单台台式机的各行按定义把显存用到 90% 以上，都通过了同一检查。
- 重读基线在 $N>1$ 时没有预测（多个请求的重读互相重叠，没有推导）；它的吞吐上界是 $b\,R/W_{\text{over}}$。

### 11.4b 含 prompt 的总吞吐

定义与 Q4 的 `run_tokens_per_s` 相同：$N$ 批同时到达，全部输出 token 数除以到最后一个 token 为止的时间。每格各自选最优的 $(b,N)$，两项门槛和内存（按完整上下文）都满足。$o$ 为每个请求的输出 token 数。

| 可忍受档，token/s | $o=32$ | $o=65$ | $o=256$ |
|---|---|---|---|
| mini ×4，30 ms | 5.9 | 8.7 | 12.9 |
| gpu_desktop ×2，30 ms | 32.3 | 55.4 | 114.5 |
| gpu_desktop ×4，30 ms | 45.8 | 73.6 | 140.4 |
| 一台 gpu_desktop 重读，保留 2 GB / 重新选保留区 | 10.1 / 12.8 | 12.5 / 16.8 | 10.2 / 16.7 |
| 一台 gpu_desktop，GPU 算 prompt、CPU 算溢出层：45 层在 GPU / 重新选层数 | 9.8 / 10.0 | 12.1 / 12.2 | 14.3 / 14.5 |
| 两台 gpu_desktop 各自独立，经 PCIe 重读，保留 2 GB / 重新选保留区 | 20.2 / 25.6 | 25.0 / 33.6 | 20.5 / 33.3 |
| 8B 切分到 mini ×4 | 111 | 189 | 400 |
| 8B 四台 mini 各一份副本 | 158 | 288 | 709 |

可交互档：gpu_desktop ×2 为 24.1 / 34.8 / 51.5；8B 切分 79.7 / 114.6 / 175.6，副本 154.5 / 275.5 / 624.9；其余 70B 配置无解。

**「GPU 算 prompt、CPU 算溢出层」不是最强的单机做法**（函数 `hybrid_round`，一次一批）：45 层在 GPU 时最大达标批是 15，卡在 TPOT 1 s（$b=15$ 为 0.974 s，$b=16$ 为 1.035 s），内存还放得下 18。它的每 token 时间随批正比增长（CPU 受算力限制），所以增大批几乎不提高吞吐（$b=12$ 到 18 只从 11.9 升到 12.2，$o=65$）。两批在途时 GPU 处理 prompt 可以与 CPU 计算重叠，近似回放给出 12.8（$o=65$）和 15.5（$o=256$），仍低于重新选保留区的重读（16.8 和 16.7）。所以在研究跑过的单机做法里，协作的倍数仍是 1.65 和 3.4。（后来找到一种研究没有跑的更强做法：两批在途、重读与 CPU 计算混用，倍数是 1.59 和 2.58，两者各有一次整长引擎运行核对，见第 14 节。）但若只允许保留 2 GB，$o=256$ 时最强的单机做法变成它（14.3 对 10.2），倍数从 5.6 降为 4.0。核对：70B 引擎上 $b=14$ 的逐 token 间隔与公式相等，TTFT 晚 3 ms；显存峰值在 $o=65$ 的六个批大小上逐字节相等。两批在途的数没有用引擎核对。

**公式（近似；对回放，6 种负载 × 3 种输出长度，误差不超过 1.3%）**：

$$X(o) \approx \frac{b\,N\,o}{\text{TTFT}_{\text{末批}} + (o-1)\,\text{TPOT}}$$

**协作相对各自独立的倍数**（$c$ 为协作，$a$ 为独立的一台，共 $k$ 台）：

$$A(o) = \frac{X_c(o)}{k\,X_a(o)} \approx \frac{b_c N_c}{k\,b_a}\cdot\frac{P_a + (o-1)T_a}{P_c + (o-1)T_c},\qquad A(\infty) = \frac{b_c N_c/T_c}{k\,b_a/T_a}$$

$P$ 为末批 TTFT，$T$ 为稳态 TPOT。$A(1) < 1$，因为处理 prompt 的速度由算力决定，协作不增加算力，还要排队和经过网络；$A$ 随 $o$ 单调升到稳态吞吐之比。两台台式机（$b=9,N=4$），负载固定：

| $o$ | 1 | 8 | 16 | 32 | 65 | 128 | 256 | 1024 | 极限 |
|---|---|---|---|---|---|---|---|---|---|
| 对保留 2 GB（$b=15$） | 0.75 | 0.97 | 1.20 | 1.59 | 2.22 | 3.00 | 3.83 | 5.01 | 5.6 |
| 对重新选保留区（$b=24$） | 0.74 | 0.88 | 1.02 | 1.26 | 1.65 | 2.13 | 2.64 | 3.38 | 3.8 |

输出超过约 9 到 15 个 token，协作才更快。输出很长时，独立的一台还会因 KV 变大而被迫减小批：$o=256$ 时各自重新选负载，倍数是 5.6 和 3.4，高于上表。函数：`total_tokens_per_s`、`sharing_advantage`、`best_total`、`spill_best_total`。

读法：
- **4 台 mini 算上 prompt 后不如一台台式机**：$o=65$ 时为 8.7 对 12.1 到 16.8 token/s，只有一半到七成；$o=256$ 时为 12.9，高于保留 2 GB 的重读（10.2），但低于另外两种单机做法（14.3 和 16.7）。
- **单轮口径对协作不利**：开头和结尾有设备空闲。如果请求源源不断，协作的上界（已证明，`sustained_tokens_per_s`，同样的 $b$）在 $o=65$ 时是 mini ×4 13.4、gpu_desktop ×2 69.2、8B 切分 234 token/s，独立的一台每次只有一批，没有这项损失。所以两台台式机在 65 个 token 时的倍数在 2.2 到 2.8 之间（对保留 2 GB 的基线）。上界没有检查 TTFT，新来的 prompt 会插在其他请求中间。
- **盲测情况**：不是盲测。这个口径是负责人转告 Q4 的新主指标和「65 个 token 时约 2 倍」之后才加的。

### 11.5 同样的批大小下三者对照（70B）

`batch_predictions.txt` 列出 $b = 1 \ldots 32$ 时流水线（$N=1$ 与填满）、4 台 mini 各自从 SSD 重读、一台台式机经 PCIe 重读、一台台式机由 CPU 算溢出层的 TTFT / TPOT / 吞吐。要点：重读的代价每一步只付一次，与 $b$ 无关，所以批越大重读基线的吞吐越接近线性增长（mini SSD：$4b/5.9$ token/s；台式机 PCIe：$b/0.93$）。但保留 2 GB 时这两条基线在 $b \ge 16$ 放不下，表中已标出。在放得下的范围内（$b \le 15$），流水线填满时的稳态吞吐比「4 台 mini 各自重读」高约 14 到 15 倍（$b=1$：10.4 对 0.7；$b=8$：81 对 5.4）；更大的批，重读基线放不下，但只在 $N \ge \lceil N^\ast\rceil = 6$ 批同时在途时才达到，TTFT 相应更长。CPU 算溢出层的台式机在 $b \ge 6$ 后受 CPU 算力限制，停在 16.6 token/s；$N=2$、$b=32$ 放不下，表中已标出。

### 11.6 放得下的模型：切分不如各跑一份（已证明）

**命题**（合并粒度，同一模型、同一 $b$、同一上下文，权重和在途请求的 KV 在每台设备上都放得下，每台设备都有请求）：
1. 稳态吞吐：切分成 $S$ 段流水，不高于 $S$ 台各跑一份完整副本。设备可以互不相同。
2. TPOT：设备相同、$N$ 是 $S$ 的倍数时，每个请求的 TPOT 不低于副本方案。**设备不相同时这一条不成立**（见下面的反例）。

**证明**：副本上一步耗时 $C_1 = \ell + \max(\Phi/F, \mathcal{B}/M)$，$\Phi$、$\mathcal{B}$ 是整个模型一步的 FLOP 和字节。切分后 $\sum_s C_s = S\ell + \sum_s \max(\Phi_s/F, \mathcal{B}_s/M) \ge S\ell + \max(\Phi/F, \mathcal{B}/M) > C_1$，所以 $C_{\max} \ge C_1/S$，吞吐 $b/C_{\max} \le S b/C_1$，后者正是 $S$ 份副本的吞吐。TPOT：切分为 $\max(T_0, N C_{\max}) \ge \max(C_1 + \sum_j D_j,\ N C_1/S)$，副本为 $(N/S)\,C_1$。∎（第 2 条，以及设备相同时的第 1 条）

设备不相同时的第 1 条：stage $s$ 有 $L_s$ 层，耗时 $\ell_s + L_s c_s$；同一台设备跑完整副本的一步是 $\ell_s + L c_s$。因为 $L_s \le L$ 且 $\ell_s \ge 0$，

$$\sum_s \frac{C_{\max}}{\ell_s + L c_s} \ge \sum_s \frac{\ell_s + L_s c_s}{\ell_s + L c_s} \ge \sum_s \frac{L_s}{L} = 1,$$

所以 $b/C_{\max} \le \sum_s b/(\ell_s + L c_s)$，右边是各自跑副本的吞吐之和。∎（自检 A10：2000 组随机参数无反例。）

**设备不相同时 TPOT 的反例（reviewer 给出，已复现）**：8B，gpu_desktop 加 mini，单向 0.2 ms，$b=1$，$N=2$，按 31/1 层切分，每个请求的 TPOT 是 0.0192 s；副本方案里分到 mini 的那一批是 0.0397 s。总吞吐仍是副本高（126 对 104 token/s）。

切分只在三种情况下可能更好，都在命题的假设之外：(1) 模型放不下，副本必须重读权重，这正是 70B 的情形；(2) $N$ 不是 $S$ 的倍数时，流水线让所有请求的 TPOT 相等，最慢请求的 TPOT 可以低于副本方案里排到两批的那台设备，总吞吐仍然不高；(3) KV 占满内存时：切分后每台只放 $1/S$ 的权重，同样的 4 台能多放约 16% 的序列（8B，每台 24 GB、保留 2 GB，按连续容量算）；KV 要到上下文很长才成为限制，3 万 token 时取整后是 21 条对 16 条，所以这点好处很小。

数值（8B，mini ×4，30 ms）：$b=1$、$N=4$ 时切分 24.7 token/s、TPOT 0.162 s，副本 100.8 token/s、0.040 s；$N=16$ 时 99.0 对 100.8，TPOT 0.162 对 0.159 s。切分要 $N \ge 17$ 才追平，并且 TTFT 更长。

### 11.7 单个请求该用几台设备（负责人的问题）

**命题（已证明，逐算子粒度）**：同类设备、各跳相同。$\text{TPOT}(S) = L c + S\,(d + \cdot) + \ldots$ 中计算项与 $S$ 无关，所以 TPOT 对 $S$ 严格递增，**最优是刚好放得下的最少台数**。TTFT 同理（每多一台多一次 $d + n_p a/B$）。70B、30 ms：mini ×2/3/4/8 的 TPOT 为 0.451 / 0.483 / 0.514 / 0.639 s；gpu_desktop 为 0.162 / 0.193 / 0.224 / 0.349 s。

**设备不相同时**：对选定的一组设备，从每层耗时最小的设备装起是最优的（`latency_split`）；decode 受内存带宽限制，所以「每层耗时最小」就是「内存带宽最高」。但「台数最少」不总成立：一台内存小而快的设备值不值得加入，取决于它接走的层省下的时间 $\Delta L\,(c_{\text{慢}} - c_{\text{快}})$ 是否超过多出的一跳 $d + a/B$。`best_subset` 对子集穷举（自检里有一个反例：两台只放得下 10 层的快设备，跳为 1 ms 时值得加入，200 ms 时不值得）。在本研究的设备池里（2 台 gpu_desktop 加 4 台 mini），5 到 100 ms 的最优都是只用两台台式机。

**两台独显台式机**：$\text{TPOT} = 0.1015\ \text{s} + 2d$（0.1015 s 含 100/300 Mbit/s 的传输和 PCIe 中转），所以达到 5 token/s 的单向时延上限是 **49.25 ms**（忽略传输和中转时是 49.92 ms）；对用户统一写「约 49 ms」。它比一台台式机独自运行、由 CPU 算溢出层（0.396 s）更快的条件是 $d < 147$ ms。

### 11.8 可检验预测与盲测情况

1. `burst_request` 给出每批每个 token 的到达时刻，Q4 的每个确定性运行都应当逐 token 相等（容差 $10^{-6}$；设备不同或链路成为瓶颈时也应相等，因为回放包含这两点）。
2. 稳态吞吐对 $b$：$b < b_\times$ 时近似线性，之后水平；对 $N$：在 $\lceil N^\ast\rceil$ 处转平。
3. 最慢一批的 TTFT 对 $b$ 和对 $N$ 都是直线，斜率分别约为 $(N+S-1)c_{\text{pre}}$ 和 $b\,c_{\text{pre}}$。
4. 8B：切分的吞吐在任何 $(b, N)$ 上都不超过四份副本。

**盲测情况**：负责人试跑的一个点（mini ×4、30 ms、$b=8$、$N=1$：TTFT 64.5 s、TPOT 0.546 s）在写公式之前我已经知道，公式给出 64.53 s 和 0.5461 s，这个点不是盲测。回放在玩具配置上对过引擎。除此之外，本节和数值表里所有 70B、8B 规模的数（$N>1$ 的 TTFT、稳态吞吐、达标吞吐、8B 对照）写下时没有读过任何 Q4 结果。台式机 CPU 溢出一行与 experimenter 已有的试点（`q2-cpu-offload`，逐算子粒度）用的是同一个计算器，不是盲测。

**事后核对**：reviewer 用引擎跑了本节 33 个配置，有效配置的数值与公式一致；experimenter 的 Q4 流水线运行共 22230 个 token 时刻，与 `burst_request` 的最大相对偏差为 $1.2\times10^{-13}$。

**没有做的**：到达不同时（Poisson 到达）的 TTFT 分布；动态组批；重读基线在 $N>1$ 时的吞吐；prompt 分块或抢占。

**界面说明（英文）**：*Serving several requests in one batch makes each token step only slightly slower, because the expensive part, reading the model's weights, is shared by the whole batch. So the group's output per second can grow many times over. The price is paid at the start: every request in a batch must have its prompt processed before any of them gets a first token, and prompts cannot share work the way token steps do. With small devices the wait for the first token therefore grows in proportion to the batch size and to the number of batches already in line, and this wait, not the token speed, is what limits how many requests the group can serve acceptably. Short answers gain the least from sharing, because most of their time goes into the prompt, and sharing does not speed up prompts: two desktops that share deliver about 1.6 times the output of two on their own at 65 output tokens and about 3.4 times at 256, each working in its best way. For a model that already fits on a single device, splitting it across devices never gives more output per second than giving each device its own full copy.*

## 12. 独显台式机由 CPU 计算溢出层（A 组，基线 B1d）

数值表：`docs/theory/supplement_predictions.txt`（`uv run python docs/theory/predictions.py --table supplement`）。逐算子粒度，单请求，prompt 256。

**模型（已证明：它就是同一主机内 GPU、CPU 两段的流水并行）**：前 $L_g = 45$ 层在 GPU（显存放得下的层数），后 $L_c = 35$ 层在 CPU，权重常驻主机内存，两段之间是 PCIe。$\text{TPOT} = L_g c_{\text{gpu}} + L_c c_{\text{cpu}} + 2\times\text{PCIe}$。函数：`gpu_cpu_offload`。

**TPOT 与 CPU 算力无关（在 $F_{\text{cpu}} > 0.18$ TFLOP/s 时）**：decode 在 CPU 上受主机内存带宽限制（拐点 $n_b = F_{\text{cpu}} e_w/(2 M_{\text{ram}})$，1 TFLOP/s 时为 5.6），所以 $\text{TPOT} \approx W_g/M_{\text{gpu}} + W_c/M_{\text{ram}} = 0.396$ s，CPU 从 0.5 到 8 TFLOP/s 都是这个值。决定它的是主机内存带宽（50 GB/s）。

**TTFT 是它的弱点，反比于 CPU 算力（已证明，prefill 在 CPU 上受算力限制）**：

$$\text{TTFT} = A + \frac{\Phi_c}{F_{\text{cpu}}},\qquad A = 0.70\ \text{s},\quad \Phi_c = L_c\,n_p\,\phi = 1.54\times10^{13}\ \text{FLOP}$$

即 $0.70 + 15.4/F_{\text{cpu}}[\text{TFLOP/s}]$ 秒：0.5 / 1 / 2 / 4 TFLOP/s 时为 31.5 / 16.1 / 8.4 / 4.6 s。TTFT 不超过 10 s 需要 CPU 达到 1.66 TFLOP/s，不超过 30 s 需要 0.53，不慢于 4 台 mini（8.2 s）需要 2.05。它正比于 prompt 长度：1 TFLOP/s 时 prompt 64 / 256 / 512 / 1024 为 4.0 / 16.1 / 32.4 / 65.4 s。函数：`cpu_prefill_coefficients`。

**prompt 留在 GPU 上算的变体（近似，比试点低 0.2 ms）**：prefill 的全部层都在 GPU 上算，CPU 那 35 层的权重经 PCIe 流入一次，TTFT = 2.03 s，与 CPU 算力无关；decode 不变。这是这台机器该有的做法，也是更公平的基线。函数：`gpu_cpu_offload(..., hybrid=True)`。

**协作对它的盈亏平衡单向时延（精确式 $d^\ast = (T_{\text{基线}} - T_{\text{PP}}(0))/S$）**：

| 协作方 | 每 token 更快，需 $d <$ | 首 token 更快（CPU 1 TFLOP/s） | 首 token 更快（对 GPU 算 prompt 的变体） |
|---|---|---|---|
| mini ×2 | 2.4 ms | 4.3 s | 永不 |
| mini ×4 | 0.5 ms | 2.0 s | 永不 |
| gpu_desktop ×2 | 147 ms | 7.3 s | 253 ms |
| gpu_desktop ×4 | 73 ms | 3.5 s | 永不 |

含义：对已经有一台独显台式机的人，4 台 mini 协作在每 token 时间上只有同一个局域网内（亚毫秒）才打平；协作的小设备数量再多也不会更快（第 11.7 节）。两台台式机协作在 147 ms 以内更快，这是有利于协作的情形。

**可检验预测**：TPOT 对 CPU 算力是水平线；TTFT 对 $1/F_{\text{cpu}}$ 是直线，截距 0.70 s、斜率 15.4 s·TFLOP/s。

**盲测情况**：不是盲测。experimenter 已有的试点（`q2-cpu-offload`，未提交代码上的试运行）用的就是这个计算器，三个 CPU 算力下的 TTFT、TPOT 与仿真相等到 $10^{-12}$ 量级；盈亏平衡时延和 CPU 算力门槛是由它推出的新数，没有与仿真比较过。

**界面说明（英文）**：*A desktop with a graphics card can also run the layers that do not fit in graphics memory on its processor, using ordinary memory. Token by token this is as fast as four small devices on a local network and faster than four small devices over the internet, because it is limited by ordinary memory speed, not by processor speed. Its weak point is the wait for the first token, which is set by processor speed and by prompt length; processing the prompt on the graphics card instead removes that weakness. Against this stronger single machine, only a group of desktops with graphics cards is clearly faster, and only when the network delay between them is below roughly 150 milliseconds one way.*

## 13. 不稳定网络下的联合达标比例（C 组，Q5）

数值表：`docs/theory/instability_predictions.txt`（`uv run python docs/theory/predictions.py --table instability`，约 4 分钟）。条件取自 `experiments/studies.py`（提交 e2e5ded）的 `q5_disconnect` 和 `q5_swings`；断连的稳定对照按负责人 #173 的新定义。单请求，prompt 256，decode 64 步，合并粒度，单向 30 ms，100/300 Mbit/s。「达标」指一次运行的 TTFT 和 TPOT 同时不超过限制。

### 13.1 预测的达标比例与界面标签

「比例」是抽象模型的 Monte Carlo（10000 次，自己的随机数）；「300 个 seed」是把研究自己的轨迹（seed 0–299）放进抽象模型得到的达标次数，没有运行引擎。标签按工作台的规则：300 次里至少 293 次达标为 Meets，至多 276 次为 Misses，之间为 Cannot tell。

| 条件（平均时长，平均间隔） | 4 台 mini，可忍受 | 标签 | 2 台台式机，可交互 | 标签 | 2 台台式机，可忍受 | 标签 |
|---|---|---|---|---|---|---|
| 时延 +50 ms（2 s，20 s） | 1.000（300） | Meets | 0.995（300） | Meets | 1.000（300） | Meets |
| 时延 +200 ms（2 s，20 s） | 1.000（300） | Meets | 0.842（250） | Misses | 1.000（300） | Meets |
| 上行降到 10 Mbit/s（10 s，60 s） | 1.000（300） | Meets | 1.000（300） | Meets | 1.000（300） | Meets |
| 断连 1 s，120 s | 1.000（300） | Meets | 0.987（300） | Meets | 1.000（300） | Meets |
| 断连 5 s，120 s | 0.980（295） | Meets | 0.891（264） | Misses | 1.000（300） | Meets |
| 断连 20 s，120 s | 0.515（152） | Misses | 0.703（213） | Misses | 0.907（279） | Cannot tell |
| 断连 5 s，30 s | 0.633（181） | Misses | 0.616（187） | Misses | 0.998（300） | Meets |
| 断连 5 s，600 s | 0.998（299） | Meets | 0.979（291） | Cannot tell | 1.000（300） | Meets |

4 台 mini 的可交互档在所有条件下都是 0（无波动时 TPOT 已是 0.51 s），标签 Misses。

有三格的标签靠近分界，换一批 seed 可能变：台式机可交互「5 s，600 s」（Meets 的机会 0.69，Cannot tell 0.31）、mini 可忍受「5 s，120 s」（0.75 / 0.25）、台式机可忍受「20 s，120 s」（Cannot tell 0.20，Misses 0.80，所以研究的这批 seed 给出的 Cannot tell 偏乐观）。

### 13.2 模型，以及断连的相关性

**已在玩具配置上验证**：`unstable_request` 逐次重放一个请求，给定引擎的轨迹时，每个 token 时刻与引擎相等（自检 B8，相对误差不超过 $4\times10^{-13}$，覆盖三类事件、两种粒度、两种设备组合）。没有在 70B 配置上与引擎比较过。

**断连不按独立的跳处理**：第 $h$ 跳的速率是发送端上行与接收端下行中较小的一个，任一端离线即为零；一台设备离线时它的上行和下行同时为零，所以相邻两跳共用一个状态。Monte Carlo、重放和下面的公式都按设备建模。离线只在传输需要该设备时才挡住请求，设备自己的计算照常进行。

### 13.3 时延波动：精确计算

符号：$x$ 为额外时延（`extra_s`），$u, v$ 为正常期和事件期的平均时长（`normal_s`、`event_s`），$\rho = v/(u+v)$，$S$ 为跳数，$m$ 为 decode 步数。

- **TTFT（已证明）**：$\text{TTFT} = \text{TTFT}_0 + x\cdot\text{Binomial}(S, \rho)$。每跳在首 token 之前恰好读一次时延，各跳独立。
- **达标比例（已证明，对抽象模型）**：各跳状态在读取时刻上构成 Markov 链，两次读取的间隔只取决于前一次读到的状态，所以联合分布可以递推算出，不需要抽样。函数 `jitter_exact`。
- **两个极限（已证明）**：事件远长于请求时 $\text{TPOT} - \text{TPOT}_0 = x\cdot\text{Binomial}(S,\rho)$；事件远短于一个 token 时 $\text{TPOT} = \text{TPOT}_0 + S\rho x$。
- **稳定对照高估 TPOT 均值**：慢的 token 把下一次读取推后，所以按 token 平均碰到事件的次数少于按时间平均。两台台式机 +200 ms 时均值为 0.1775 s，稳定对照为 0.1943 s。同一条件下对照能达到 0.2 s，而 16% 的运行达不到：**平均值达标不说明每次都达标**。

### 13.4 断连：由余量决定（近似）

一次请求能吸收的等待时间是它的余量：首 token 之前 $\theta_1 - \text{TTFT}_0$，之后 $m(\theta_2 - \text{TPOT}_0)$。

| | 首 token 之前 | 64 个 token 合计 |
|---|---|---|
| 4 台 mini，可忍受 | 21.8 s | 31.3 s |
| 2 台台式机，可交互 | 8.4 s | 2.7 s |
| 2 台台式机，可忍受 | 28.4 s | 53.9 s |

断连的次数近似为 Poisson，均值 $S\cdot(\text{工作时间})/u$，每次损失指数分布的 $v$。达标比例就是总损失不超过余量的概率。函数 `outage_pass_probability`：`mode="chain"` 精确处理重叠的断连，并假设任一设备离线就立即停下，因此偏低；`mode="single"` 是闭式，忽略重叠。

误差（对 Monte Carlo）：台式机各点不超过 0.011；mini 在断连占比 1% 到 4% 时不超过 0.008；mini 在断连占比 14% 时 `chain` 偏低 0.04 到 0.09，`single` 偏高 0.02 到 0.07。占比高时以 Monte Carlo 为准。

**外推：达标比例 95% 所需的平均在线间隔**（`chain`）：

| 平均断连时长 | 4 台 mini，可忍受 | 2 台台式机，可交互 | 2 台台式机，可忍受 |
|---|---|---|---|
| 1 s | 8 s | 40 s | 不超过 1 s |
| 5 s | 90 s | 280 s | 9 s |
| 20 s | 22 分钟 | 15 分钟 | 4 分钟 |
| 60 s | 87 分钟 | 41 分钟 | 27 分钟 |

用 Monte Carlo 抽查了 4 点：台式机可交互 5 s / 330 s 为 0.958（公式 0.958），1 s / 20 s 为 0.888（0.877）；mini 可忍受 5 s / 80 s 为 0.948（0.937），20 s / 900 s 为 0.932（0.926）。其余各格没有抽查。离线占比超过 10% 的格子（mini 的 1 s，台式机可忍受的 1 s 和 5 s）只能看作量级。

### 13.5 带宽波动

每步只传 16 KB，上行一直停在 10 Mbit/s 时 TPOT 也只从 0.510 升到 0.546 s（mini）、从 0.158 升到 0.170 s（台式机）。影响集中在首 token：全程低速时 TTFT 为 17.2 s 和 4.6 s。两者都在各自可达的限制之内，所以无论事件怎样分布都达标（已证明：全程低速是最坏情形）。

### 13.6 可检验预测与盲测情况

1. 每个点 300 次中的达标次数应当与表里的重放次数一致，因为轨迹相同，而且抽象模型与引擎在玩具配置上相等；70B 配置上没有比较过。若有差异，先检查抽象模型在 70B 边界情形下的假设，并把那个 seed 发给我。（措辞按 reviewer 的意见修改，原文是「恰好等于」；修改时还没有看过任何 Q5 正式结果，预测的数字没有动。）
2. +200 ms 时 TPOT 的均值低于它的稳定对照。
3. 在断连时长 5 s 一组里，两台台式机的可交互比例随 $1/u$ 近似按 $e^{-\text{常数}/u}$ 下降。
4. 稳定对照几乎看不出断连的代价，而随机运行的最长间隔与断连时长同量级。

**盲测情况**：全部是盲测。写定前我没有打开任何 Q5 的运行结果。重放用了 `experiments/scenarios.py` 的轨迹生成函数，所以它不能检验轨迹的分布本身；我另外核对过断连轨迹的平均时长和指数尾，与声明一致。

**没有覆盖**：设备离开后不再回来（第 6b 节）、重连开销、多台设备同时受同一原因影响、多请求在途时的波动、台式机由 CPU 计算的单机基线。事件的频率和时长都是假设值，没有实测依据。

**界面说明（英文）**：*How much a disconnection hurts depends on how much time the request can spare. A request absorbs waiting until its spare time is used up; after that it misses its limit. Four small devices are never fast enough for the interactive limits, but under the tolerable limits they can lose about half a minute in total while generating 64 tokens. Two desktops meet the interactive limits on a steady network, but with less than three seconds to spare over the same 64 tokens, so one disconnection of five seconds is enough to miss them if it stops the request. Short delays and a slow uplink matter much less than disconnections, because each token sends only a small message. The average network speed is a poor guide: a steady network with the same average looks fine in cases where many individual requests fail. The rates of disconnection used here are assumptions, not measurements.*

### 13.7 与正式结果的比较（2026-12-19，看到结果之后写）

数据：`experiments/results/q5-disconnect/study.json` 和 `q5-swings/study.json`，由提交 1a24705 的干净代码生成。预测数值在更早的提交 c321822 里写定，之后没有改过。以下是我自己读 `study.json` 核对的。

| 预测 | 结果 |
|---|---|
| 1. 达标次数与重放一致 | **符合**。16 个随机点、两档限制共 32 个数全部相等；4800 次运行逐个 seed 的达标判断也全部相同。TTFT、TPOT 和最长间隔的相对误差都不超过 $5\times10^{-12}$，所以抽象模型在 70B 配置上也与引擎一致 |
| 2. +200 ms 时 TPOT 均值低于稳定对照 | **符合**。mini 0.566 对 0.583 s，台式机 0.177 对 0.194 s |
| 3. 5 s 断连组，台式机可交互比例近似按 $e^{-\text{常数}/u}$ 下降 | **没有矛盾，但检验很弱**。间隔 30 / 120 / 600 s 时比例为 0.623 / 0.880 / 0.970，折算的常数为 14 / 15 / 18 s，最后一个只由 9 次未达标决定 |
| 4. 稳定对照看不出断连，最长间隔与断连时长同量级 | **前半符合，后半要加条件**。稳定对照的 TPOT 最多只升 0.0015 s。最长间隔的均值在 mini 上与断连时长同量级，在台式机上只有它的 7% 到 74%，因为多数短请求根本没遇到断连 |

稳定对照（16 个点）的 TTFT 和 TPOT 与数值表在显示精度内相等。

**哪些是盲测**：本节所有 Q5 的数值和四条预测都是在看到任何 Q5 结果之前写定的。当时 experimenter 的试跑结果已经在磁盘上，我没有打开。有两点不算独立检验：重放用的是研究自己的轨迹生成函数和同样的 seed；第 1 条的措辞在正式结果出来前由「恰好等于」改为「一致」。Q4 的最优负载不在本节：两台台式机协作对各自独立，输出 65 个 token 时约 2 倍是负责人事先告诉我的，不是盲测；256 个 token 时的数是盲测，也与正式结果相等（114.46 对 33.30 token/s）。

**一致说明什么**：说明公式和重放正确描述了仿真器，**不说明仿真器描述了真实网络**。300 个 seed 本身也有抽样误差：台式机可交互「断连 1 s，每 120 s」是 300 次全部达标，而 Monte Carlo 的长期比例是 0.987，所以「300 次都达标」不等于不会失败。

## 14. 单机的总线和主存更快时，两台台式机协作还剩多少优势（盲测）

写于 2026-12-19。写定时研究对 PCIe、主存和长 prompt 三个实验的正式运行已经开始，但我没有看过它们的任何结果。与结果的比较在 14.5。数值表：`docs/theory/lone_predictions.txt`（`uv run python docs/theory/predictions.py --table lone`）。场景同前：70B，两台台式机协作，单向 30 ms，100/300 Mbit/s。单位 GB/s。

**结论**
1. 协作的总吞吐优势主要取决于单机的 PCIe。50 GB/s 时只剩 1.03 倍（输出 65 个 token）和 1.42 倍（256 个）。
2. 反转点是 PCIe 54（65 个 token）和 98 GB/s（256 个）。如果单机软件能把重读与计算完全重叠，提前到 39 和 59。
3. 即使 PCIe 是 20，3.44 倍也只对「一次一批」的单机成立：单机同时处理两批、重读与 CPU 计算并用，可达 22.2 token/s，倍数降到 2.58（研究没有跑；一次整长引擎运行与公式一致，见 14.4）。
4. 主存达到约 110 到 120 GB/s 时，单机自己也能进入可交互档，但只够 1 到 2 个请求；协作的可交互总吞吐仍是两台各自独立的约 2 倍。
5. prompt 超过约 600 个 token 时，协作的首 token 不再领先；PCIe 50 时只要约 210 个。

### 14.1 总吞吐（可忍受档，含 prompt）

「重读」是研究的做法。「混合」是两批在途、部分溢出层重读、部分由 CPU 算。「预取」假设重读与计算完全重叠，仿真器不支持。倍数是协作对两台各自独立：

| PCIe | 65 个：重读 / 混合 / 预取 | 256 个：重读 / 混合 / 预取 | 重读的最优批（65 / 256） |
|---|---|---|---|
| 20 | 1.65 / 1.59 / 1.46 | 3.44 / 2.58 / 2.43 | 24 / 18 |
| 25 | 1.45 / 1.46 / 1.27 | 2.35 / 2.30 / 2.00 | 24 / 24 |
| 32 | 1.27 / 1.37 / 1.10 | 1.96 / 2.17 / 1.62 | 24 / 24 |
| 40 | 1.14 / 1.29 / 0.98 | 1.68 / 1.97 / 1.35 | 24 / 24 |
| 50 | 1.03 / 1.20 / 0.89 | 1.42 / 1.78 / 1.13 | 25 / 25 |

**更正（看到研究结果之后）**：256 个 token 的「混合」一列原来是 2.55 / 2.28 / 2.10 / 1.93 / 1.77。由 CPU 计算的层，其 prompt 的 KV 是显卡写下的；原公式假设交给 CPU 后显存立即释放，而仿真器把 KV 保留到运行结束。PCIe 20 的原配置因此需要 24.14 GB，引擎的整长运行以显存不足中止。现在的数按仿真器的规则重新选了配置，其中只有 PCIe 20 的数有整长引擎核对（一致），其余四个是计算值。如果真实软件释放这份副本，旧数仍然成立。65 个 token 的数、「重读」和「预取」都没有变。

「重读」一列与负责人的估算相同。协作的总吞吐与 PCIe 无关（20 到 50 只差 0.01%），因为跨设备的传输受上行带宽限制。主存对「重读」没有影响，对「混合」的影响小于 1.5%，因为批大时 CPU 受算力限制。PCIe 达到约 32 以后，混合不再比重读强。

**反转点（已证明，批固定）**：单机每一步 $T = W_o/B_p + g$，$W_o$ 是重读的字节数，$B_p$ 是 PCIe，$g$ 是计算；prompt 同理为 $P = W_o/B_p + p$。$k$ 台各自独立追上协作的 $X_c$ 时，

$$B_p^\ast = \frac{o\,W_o}{\dfrac{k\,b\,o}{X_c} - p - (o-1)\,g}$$

批大小 $b$ 由首 token 30 s 的限制定在约 25：处理一条 256 token 的 prompt 要 1.18 s，与 PCIe 几乎无关。所以 PCIe 加快以后，单机不是靠更大的批，而是靠每一步更快追上来。256 个 token 在 20 GB/s 时例外：TPOT 1 s 把批压到 18，所以从 20 到 25 倍数骤降。函数：`bus_break_even`、`spill_best_total`、`lone_round`、`lone_best`。

**现实约束**：重读的权重都来自主存，所以实际重读速率不超过主存带宽。仿真器的 PCIe 复制不占用主存带宽，PCIe 高于主存的点不可信；反转点因此要求主存同样快。

### 14.2 单个请求

单机（GPU 算 prompt、CPU 算 $L_c$ 层）的每 token 时间约为 $L_g w/M_{\text{gpu}} + L_c w/M_{\text{ram}}$，协作为 $0.1015 + 2d$。主存越快，协作领先的时延上限越低：

| 主存 | 45 层在 GPU（研究的做法） | 时延上限 | 49 层在 GPU | 时延上限 |
|---|---|---|---|---|
| 50 | 0.396 s | 147 ms | 0.362 s | 130 ms |
| 80 | 0.269 s | 84 ms | 0.250 s | 74 ms |
| 100 | 0.227 s | 63 ms | 0.212 s | 55 ms |
| 150 | 0.171 s | 35 ms | 0.163 s | 30 ms |

单个请求用不到 2 GB 保留区，49 层放得下，所以更公平的上限是右边一列。30 ms 时，主存 152（49 层）或 163（45 层）让单机与协作一样快；100 ms 时是 63 或 69。CPU 的 1 TFLOP/s 要到主存约 280 才成为单个请求的瓶颈，所以在 50 到 150 内不是。

**可交互档（每 token 0.2 s）**：单机在主存 109（49 层）或 119（45 层）时达到。这时「只有协作能进入可交互档」不再成立。但 CPU 算力只允许批 1 到 2：主存 150 时单机总吞吐为 9.2（65 个 token）和 10.9（256 个），协作为 34.8 和 51.5，是两台各自独立的 1.9 和 2.4 倍。只加快 PCIe 到 50，单机进不了可交互档（每 token 约 0.36 s）。

### 14.3 首 token 与 prompt 长度

两边处理 prompt 的算力相同，差别只有：单机要把 $W_c$ 字节权重经 PCIe 流入一次，协作要把 prompt 的激活经上行传一次。所以协作领先当且仅当（近似）

$$n_p < \Big(\frac{W_c}{B_p} - 2d\Big)\frac{B}{a}$$

$W_c = 16.8$ GB，$a = 16384$ B，$B$ 是上行 12.5 MB/s。每个 prompt token 让协作多花 1.3 ms。

| PCIe | 30 ms | 100 ms | 1024 个 token 时，协作对单机 |
|---|---|---|---|
| 20 | 597 | 490 | 6.21 对 5.65 s |
| 32 | 357 | 250 | 6.21 对 5.33 s |
| 50 | 212 | 105 | 6.21 对 5.14 s |

（数字是协作不再领先的最短 prompt；49 层在 GPU 时再少约 30 到 70 个。）差距不大：1024 个 token 时只慢 10% 到 21%，而且两边都在 10 s 以内。门槛正比于上行带宽。

### 14.4 核对与没做的

- **混合做法需要特定的调度**：处理器做完一批的整段再换下一批。仿真器默认的 `fifo` 逐算子交错，两批不重叠，短运行里每 token 时间约为两倍，而且放不下。所以研究按现有做法跑不出这一列。
- **混合做法的整长引擎运行**（PCIe 20，两批各 11 条）。命令是 `uv run python docs/theory/check_predictions.py --mixed` 加常驻层数、重读层数、批大小、批数、输出 token 数，例如 `--mixed 44 14 11 2 65`。65 个 token 约 4 分钟；256 个 token 超过一小时，占约 4.5 GB 内存。

  | 输出 | 常驻 / 重读 / CPU 层数 | 公式：token/s、首 token、TPOT、显存 | 引擎 |
  |---|---|---|---|
  | 65 | 44 / 14 / 22 | 17.3997、27.771 s、0.8438 s、23.622 GB | 17.3997、27.774 s、0.8438 s、23.623 GB：**一致** |
  | 256（更正前的配置） | 43 / 15 / 22 | 旧公式 23.63 GB，更正后 24.14 GB，放不下 | `NO_PROGRESS`，`CAPACITY_BLOCKED`，中止时 24.00 GB |
  | 256（更正后的配置） | 42 / 15 / 23 | 22.151、27.868 s、0.886 s、23.635 GB | 22.151、27.870 s、0.8861 s、23.635 GB：**一致** |

  PCIe 25 的旧配置（43 / 17 / 20 层，两批各 12 条）同样以 `CAPACITY_BLOCKED` 中止，中止时 24.00 GB。表中三行的引擎结果都由上面的仓库命令得到；PCIe 25 的这次中止用的是临时脚本。其余 PCIe 的混合数没有整长核对。
- 自检 B12 在另外两种总线和主存速度上核对了短运行的 TPOT 和速度，并在三种负载上核对了显存峰值。
- **显存更正不影响研究用过的单机做法**：重读做法没有由 CPU 计算的层，不存在这份副本；一次一批的「GPU 算 prompt、CPU 算溢出层」有这份副本，但它的显存峰值出现在处理 prompt 时，最大达标批 15 受 TPOT 限制。这两种做法的显存公式与 `q4-batching`、`q4-bus-speed` 的单机运行比较过：后一种跑过的所有批（1 到 16 之间共 10 个）逐字节相等；重读做法有 9 种批大小与输出长度的组合逐字节相等，包括全部最优批。重读的其余几个点用了与公式不同的保留区，没有可比性。
- 「预取」没有引擎核对，是理想值。没有考虑更强的 CPU；CPU 更快会同时抬高混合做法和单机的可交互吞吐。
- 没有搜索三批以上的最优（三批在 20 到 50 GB/s 都弱于两批）。

**可检验预测**：(1) 14.1 的「重读」列：达标最优批和总吞吐；(2) 协作的总吞吐不随 PCIe 变；(3) 14.2 中 45 层的四个 TPOT，首 token 2.030 s 不随主存变；(4) 14.3 的三行首 token 时间。

**界面说明（英文）**：*Two sharing desktops win because together their graphics cards hold the whole model. A lone desktop's card cannot, and it has two ways to cope. It can copy the missing weights to the card again for every token, and then the connection to the card sets its speed. Or its processor can compute the missing layers from main memory, and then the speed of main memory matters when there are few requests, and the speed of the processor when there are many. With a connection to the graphics card two and a half times as fast as assumed here, two desktops working separately almost match the sharing pair for short answers, and the pair keeps a lead of about 40 percent for long ones. Main memory more than twice as fast lets a lone desktop answer one or two requests at interactive speed. Sharing keeps its advantage when many requests are served at once, but long prompts reduce it, because the whole prompt must cross the slow uplink. These figures were calculated before the simulation results were read, and the simulations that were run agree with them. For interactive speed, the simulations covered one request with main memory two and three times as fast: three times was enough, twice was not. The exact speed needed, and the case of two requests, were only calculated.*

### 14.5 与正式结果的比较（2026-12-19，看到结果之后写）

数据：`experiments/results/` 下的 `q4-bus-speed`、`q2-host-memory` 和 `q1-prompt` 三个 `study.json`，由提交 c5d8f36 的干净代码生成。预测在提交 098db48 里写定，之后数字没有改过。以下是我自己读 `study.json` 核对的。

| 预测 | 结果 |
|---|---|
| 1. 「重读」列的最优批和总吞吐 | **符合**。PCIe 20 / 25 / 32 / 50、两种输出长度共 8 个点，最优批全部相同，总吞吐的相对误差不超过 $4\times10^{-5}$。倍数为 1.65 / 1.45 / 1.27 / 1.03（65 个 token）和 3.44 / 2.35 / 1.96 / 1.42（256 个） |
| 2. 协作总吞吐不随 PCIe 变 | **符合**。20 到 50 只升 0.01% 以内（55.362 到 55.365，114.463 到 114.467 token/s） |
| 3. 45 层的四个 TPOT，首 token 不随主存变 | **符合**。0.3959 / 0.2692 / 0.2269 / 0.1706 s，首 token 都是 2.030 s |
| 4. 首 token 与 prompt 长度 | **PCIe 20 一行符合**：四个长度、两边共 8 个数，误差不超过 $2\times10^{-4}$。512 个 token 时协作仍领先（3.11 对 3.22 s），1024 个时落后（6.21 对 5.65 s），与门槛 597 相容。**另外两行只检验了 256 个 token 的单机一侧**（32 时 1.714 s，50 时 1.524 s），也符合 |

**没有被检验的**：PCIe 40；「混合」和「预取」两列（研究没有跑）；反转点 54 和 98；可交互档的主存门槛 109 到 119 和批 2 的总吞吐（研究只跑了单个请求：主存 100 时每 token 0.227 s，达不到；150 时 0.171 s，达到，与门槛相容）；100 ms 时的 prompt 门槛。研究只跑了公式给出的最优批和它左右各一个批，较大的一侧都超出限制，所以「最优」仍然依赖公式，而不是完整搜索。

**一致说明什么**：公式和仿真器对同一套计费规则的计算相同。它不说明真实台式机的 PCIe 重读能达到标称速度，也不说明 CPU 真能有 1 TFLOP/s。

## 15. 用公开跑分校准的真实设备（盲测）

写于 2026-12-19，没有看过仿真器对这些设备的任何结果。四张数值表：`docs/theory/real_predictions.txt`（先提交，保持原样；`uv run python docs/theory/calibration.py`）和 `docs/theory/real_predictions_added.txt`（同日在来源核对之后、对应的正式仿真之前补充；同一命令加 `--added`，约 10 分钟），`docs/theory/real_predictions_desktop.txt`（改用有公开来源的台式机 CPU，由提交 a4ceea7 的 `--desktop` 生成），以及 `docs/theory/real_predictions_limits.txt`（在前一张上补了批大小限制、实际条数和批 256 的系数，共有的数值完全相同；现在的 `--desktop`，约 5 分钟）。15.5 和 15.8 列出补充时改了什么。**单台台式机以 15.8 为主结果**；15.5 和 15.7 中用 1 TFLOP/s、60 GB/s 的数只用来检验先前的预测。

**结论（都依赖下面的校准和假设）**
1. **小设备协作不如买一台内存更大的小主机。** 单台 Mac mini M5 Pro 64 GB 每 token 0.138 s。两台 M6 32 GB 协作要 0.330 s，三台 Orin NX 要 0.61 到 0.81 s，四台 M4 16 GB 要 0.550 s（单向 30 ms）。主要原因不是网络：每个 token 都要依次读完全部权重，而小设备的内存慢 1.8 到 5.1 倍，所以即使网络时间为零也慢 1.8 到 5 倍（15.9）。多请求时也是单台更高。
2. **两台 RTX 4090 或 3090 协作，单个请求约比单台快一倍**（2.01 和 1.93 倍；主存在 50 到 90 GB/s 之间时为 1.5 到 2.5 倍）。但它只比一台 M5 Pro 快 10%（4090）或 3%（3090）；单向时延超过 36 ms 或 32 ms 就慢于后者，这两个交点与主存无关。
3. **多请求时，4090 的优势取决于请求数和输出长度**（范围含批处理修正，15.8）。两台电脑合计最多 64 条请求时，协作是两台各自独立的 1.5 到 2.5 倍（65 个 token）或 1.9 到 3.5 倍（256 个）。请求不限时，65 个 token 约等于 1（0.93 到 1.04），两边没有实质差别；256 个为 2.5 到 2.7 倍。总线若为 26 GB/s，后两个数降为约 0.8 和 2.0 到 2.3。3090 请求不限时为 1.1 到 1.3 和 2.4 到 2.6 倍。
4. **RTX 5090 上协作基本没有价值。** 单个请求只快 4%，主存达到 80 GB/s 时单台更快。多请求时（按请求数比较，或都不限），65 个 token 为 0.4 到 1.0 倍，256 个为 0.8 到 1.3 倍。
5. 可交互档（每 token 0.2 s）：单台 4090 和 3090 约需 0.25 s，只有协作做得到；主存若达到 90 GB/s，单台也能服务单个请求（0.189 和 0.194 s）。5090 单台自己就能做到。
6. **405B 级稠密模型：上述小设备和小主机单台都放不下，协作能运行，但很慢**：模型值为每 token 0.81 到 1.33 s，首 token 约 12 到 16 s（取决于设备、台数和时延）。按两个公开实测的偏差外推，每 token 都约为 1 s 或更长（15.6）。

### 15.1 反推方法

仿真器每个算子计费 $\lambda + \max(\text{FLOP}/F,\ \text{字节}/M)$。生成 token 时每个算子都受内存限制，所以

$$t = 9L\lambda + D/M$$

$L$ 是层数，$D$ 是每 token 读写的字节数，$\lambda$ 是每个算子的固定开销（`launch_s`），$M$ 是有效内存带宽（`memory_Bps`）。同一台设备有两种大小的权重文件时，两个方程解两个未知数；$F$ 再由 pp512 解出。对参与拟合的数，这是精确解（自检 A12）。

- **固定开销不能忽略**：它占 7B 每 token 时间的 11% 到 20%。只用一个文件、把它并入带宽，会让 70B 平均慢 33%（24 组，最多慢 52%），因为 70B 每层大 4.2 倍，固定开销并不随之变大。
- KV 读取：7B 在 tg128 中占字节数的约 1%，影响很小。
- 仿真器没有输出层；它占 7B 的约 3%、70B 的不到 1%，所以 70B 的预测偏慢约 2%。
- 用 `fuse_stages` 时一段只有一个算子，`launch_s` 要乘以 9 和该段的层数。

### 15.2 没有参与校准的实测

| 检验 | 误差（预测 / 实测 − 1） |
|---|---|
| 全部 25 种配置，由 8B 的两个文件预测 70B 的 token/s | 平均绝对值 8.6%，中位数 −3.9%，范围 −25% 到 +53% |
| 同上，去掉 M1 Max 64 GB | 平均绝对值 6.8%，范围 −25% 到 +4% |
| 24 种配置（同样不含 M1 Max），70B 的 prompt 速度 | 平均绝对值 17%，范围 −23% 到 +67% |
| 两张 RTX 4090 / 3090（同一台机器内按层切分），70B | −2.7% / −2.4% |
| Strix Halo，70B | token/s +9.5% 到 −1.7%（实测 4.5 到 5.01）；prompt 对 HIP 后端 +2.2%，但另一位测试者用 Vulkan 只有 34 到 36 token/s，用 ROCm 只有 23，预测是它们的 2.7 到 4.2 倍 |
| 4 台 Framework Desktop / M3 Ultra 512 GB，405B | token/s +23% / +31%；前者的 prompt 快了约 4 倍（15.6） |
| M1 Max / M1 Ultra / M3 Ultra，70B | +2.8% / +24% / −7%（实测的量化格式没有写明） |
| 批处理，7B，批 2 到 32：DGX Spark / M2 Ultra | 每步时间偏短 7% 到 19% / 15% 到 66% |

M1 Max 64 GB 的 +53% 是最差的一项：该来源测得 4.34 token/s，同一芯片的另一处实测是 7.25。原因可能是内存不足，这是推测，所以主数字包含它。**最弱的两环**：批处理偏乐观（15.7 给出修正），Strix Halo 的 prompt 时间随软件后端相差 4 倍（Strix Halo 的首 token 时间只能当作最好情况）。总吞吐应当作上限看，单个请求的每 token 时间更可靠。

### 15.3 网络之外的每跳开销

- **llama.cpp**：一台 Framework Desktop 跑 70B 为 5.01 token/s，四台经 2.5 Gbit/s 为 4.42；另一种后端为 4.47 和 4.07。折合每跳 5.5 到 6.7 ms（把 token 返回也算一跳）。预测中每跳加 7 ms。它与单向时延直接相加，所以不需要新参数。
- **Petals**：RTT 从不到 5 ms 升到 100 ms 时，3 台多花 0.21 s，12 台多花 0.95 s，即每台 70 到 79 ms。若数据直接在服务器之间传，每台应约 50 ms；若每台都与客户端往返，应约 100 ms。实测在两者之间，而论文没有写明转发方式，所以不能把差额都算作软件开销。在 RTT 小于 5 ms 时，多出 9 台使每步多 0.20 s，即每台 23 ms，这是含网络和切分的上限。
- **影响**：经客户端中转时，$S$ 台的跳数由 $S$ 变为至多 $2S$。两台协作、且其中一台就是客户端时，跳数不变，所以上面两台台式机的结论不受影响；三台以上的小设备会更慢。

### 15.4 瓶颈怎样变

真实 4090 处理 prompt 的算力约为旧假设的 7 倍，30 s 的首 token 限制不再由算力决定。协作时改由**上行带宽**决定：每条 256 token 的 prompt 要传 4.2 MB，在 100 Mbit/s 上占 0.34 s，所以总共只能有约 75 条。单机时改由**显存里的 KV 和 1 s 的 TPOT** 决定：批越大，留给权重的显存越少，重读越多。输出变长使单机的批从 79 降到 53，协作几乎不变，所以长输出时协作的优势大得多。

### 15.5 哪些是实测，哪些是假设

- **公开实测**：各设备的 7B 跑分（M6 的 build 是 `0c1e570`）、4090 和 3090 的 8B F16、Strix Halo 的 215 GB/s、5090 的总线速度（单篇文章）。4090 的 24 GB/s 只来自一位用户，他的卡是 4090 D，内存降到了 4000 MT/s。
- **反推**：$M$、$\lambda$、$F$，以及每跳 7 ms。
- **假设**：AGX Orin 的 $\lambda$（取 17 µs；取 5 到 25 µs 时 70B 为 3.6 到 4.3 token/s）；5090 的 $\lambda$ 等于 4090；3090 的总线速度等于 4090；Orin NX；台式机主存和 CPU 1 TFLOP/s；各设备的可用内存；30 ms 与 100/300 Mbit/s 的网络。

**来源核对之后的补充和修改**（不改动先提交的表）：

- **Orin NX**：数据来自 Orin Nano 8 GB 在 25 W 模式下的 Qwen3 8B Q4_K_M，pp512 为 355.5、tg128 为 12.64 token/s，见 <https://turingpi.com/jetson-orin-nano-8gb-llm-benchmark/> 表中「Qwen3 8B Q4_K_M」一行。把 Orin NX 当作与它相同是假设。若改为按 AGX Orin 的规格缩小（带宽一半，算力 0.353 倍），三台协作在 5、30、100 ms 为 0.533、0.608、0.818 s，原来是 0.733、0.808、1.018 s。两种都远慢于一台 M5 Pro，结论不变。
- **主存速度**（单台台式机，CPU 算力 1 TFLOP/s，这里对结果没有影响；主结果取 64 GB/s，见 15.8；CPU 承担放不下的层，单个请求，每 token 时间；括号内是两台协作在 30 ms 快多少倍，以及两者相等的单向时延）。4090 和 3090 的协作优势在 50 到 90 GB/s 内都成立；5090 在 80 GB/s 时反转。公开的 CPU 跑分（Core Ultra 9 285K，Phi-4 mini，15.7 的同一来源）折合 64 到 73 GB/s，支持取这个范围的中段，这是一台机器的数据。

| | 50 GB/s | 60 | 80 | 90 |
|---|---|---|---|---|
| RTX 3090 | 0.318 s（2.39 倍，123 ms） | 0.272（2.04，99） | 0.213（1.60，70） | 0.194（1.45，60） |
| RTX 4090 | 0.313 s（2.50 倍，124 ms） | 0.267（2.13，101） | 0.208（1.66，71） | 0.189（1.51，62） |
| RTX 5090 | 0.131 s（1.25 倍，43 ms） | 0.115（1.09，35） | 0.092（0.88，24） | 0.085（0.81，20） |

- **Mac 的可用内存**：表中的 12、24、56 GiB 需要调高系统给 GPU 的默认上限。按默认上限（社区报告约为 32 GB 以下取三分之二、以上取四分之三），70B 的台数和负载都不变：仍是四台 M4、两台 M6、一台 M5 Pro。405B 需要五台 M5 Pro，四台放不下。
- **同一房间**（0.2 ms，1 Gbit/s，仍含每跳 7 ms）的单个请求也已补充在表中。
- **没有做**：没有考虑价格和功耗；5090 单机的最优批碰到了搜索上限 160（仿真的最优为 171 到 172，吞吐只高不到 1%，见 15.9）；没有预测同一房间的张量并行。

### 15.6 单台都放不下的模型（405B 级）

126 层、hidden 16384、128 个注意力头、8 个 KV 头、intermediate 53248、4.5 bit，共 225.9 GB。单个请求，prompt 256，生成 8 步，上行 100 Mbit/s，每跳 7 ms 软件开销。首 token / 每 token（秒）：

| | 同一房间 | 5 ms | 30 ms | 100 ms |
|---|---|---|---|---|
| 5 × Mac mini M5 Pro 64 GB | 11.8 / 0.822 | 14.2 / 0.855 | 14.3 / 0.980 | 14.7 / 1.330 |
| 4 × Mac mini M5 Pro 64 GB（须调高内存上限，余 2.7 GB） | 11.7 / 0.814 | 13.5 / 0.841 | 13.6 / 0.941 | 13.9 / 1.221 |
| 2 × Strix Halo 128 GB | 15.4 / 1.084 | 16.1 / 1.096 | 16.1 / 1.146 | 16.2 / 1.286 |

- **每 token 时间由读权重决定**（五台 M5 Pro 约 0.79 s），所以加设备不会变快：流水线中各段依次工作，多一台只多一跳。设备越多，对时延越敏感：斜率就是台数。两组在约 85 ms 处交叉。
- **可忍受档（1 s），模型值**：五台 M5 Pro 在单向 34 ms 以内达到，四台在 45 ms 以内，Strix Halo 在任何时延下都达不到。这两个门槛没有计入下面的偏差。
- **与公开实测的偏差**：同样的方法预测四台 Framework Desktop 为 0.86 token/s，实测 0.70（Vulkan，<https://github.com/geerlingguy/ai-benchmarks/issues/21#issuecomment-3164569199>）；M3 Ultra 512 GB 单台预测 2.57，实测 1.96（Metal，<https://github.com/geerlingguy/ai-benchmarks/issues/42>）。即设备部分的时间要乘 1.23 或 1.31，原因没有查清。
- **按这两个比值外推**（设备和后端都不同，是近似）：五台 M5 Pro 每 token 在同一房间为 1.01 到 1.07 s，5 ms 为 1.04 到 1.10，30 ms 为 1.16 到 1.22，100 ms 为 1.51 到 1.57。即在所有测试时延下都约为 1 s 或超过，上面的门槛不再成立。
- **表值还偏乐观约 6%**：表中权重用 4.5 bit，公开实测的 Q4_K_M 文件折合 4.78 bit。上面两个比值是用 4.78 bit 算的，没有包含这一项。
- **prompt 的误差更大**：那四台机器实测 4.0 到 4.6 token/s，预测 16.5，所以 Strix Halo 的首 token 可能接近 1 分钟。
- **「更大的模型是不是协作才有价值」**：对这些设备，协作确实是唯一能把它放进内存的办法，但速度约为每秒 1 个 token，不适合对话。公开数据中，单台 512 GB 的 Mac Studio（即上面的 M3 Ultra）为 1.96 token/s，比协作的预测快约一倍。
- **混合专家模型可能不同（猜想，仿真器表达不了）**：同一个四机集群跑 671B 的 DeepSeek（Q2，211 GiB）为 8.25 token/s（<https://github.com/geerlingguy/ai-benchmarks/issues/21#issuecomment-3164571477>），比大小相近的 405B（226 GiB）快 12 倍，因为每个 token 只读一小部分权重。若把 4 个单向时延加上去，30 ms 时约 0.24 s，100 ms 时约 0.52 s，落在可忍受档内；若数据须经主机中转，时延要加倍。这是协作最可能有价值的方向，但没有仿真支持。

### 15.7 批处理误差，以及旧 CPU 假设下的倍数（敏感性）

**批处理误差的来源**：llama.cpp 跑 Phi-4 mini Q4_K_M，批 1 到 256（<https://github.com/ggml-org/llama.cpp/discussions/18030>）。实测每步时间是仿真计费的多少倍：

| 批 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| RTX 3090 | 1 | 1.31 | 1.74 | 2.57 | 1.67 | 1.79 | 1.41 | 1.39 | 1.62 |
| RTX 3060 | 1 | 1.23 | 1.82 | 2.89 | 2.17 | 2.77 | 2.62 | 2.60 | 3.04 |
| CPU（Core Ultra 9 285K） | 1 | 1.52 | 1.69 | 2.19 | 1.83 | 1.47 | 1.46 | 1.46 | 1.50 |

误差不随批单调增大；RTX 3060 在批 8 以上为 2.2 到 3.0 倍。**修正方法**：这是整步时间之比，所以把 prompt 之后各步中**设备侧的全部时间**（计算、设备自己的内存访问、每个算子的固定开销）都乘以这个倍数；不变的只有经总线的重读、每跳开销和网络传输。然后重新找最优负载。**近似**：系数来自一个小模型，搬到 70B、4090 和 5090 上没有验证。

**旧假设下的倍数**（CPU 1 TFLOP/s、主存 60 GB/s）。只用来检验先提交的预测，主结果见 15.8。可忍受档，30 ms；「修正后」是 3090 与 3060 两组系数给出的两个值，系数只用到批 128，CPU 也沿用显卡的系数。单台取「反复读取」和「CPU 分担」中较快的一种：

| | 输出 | 批 ≤ 8：仿真器 → 修正后 | 批 ≤ 16 | 不限 |
|---|---|---|---|---|
| RTX 3090 | 65 | 3.19 → 3.28、3.12 | 2.63 → 2.44、2.35 | 1.19 → 1.13、1.30 |
| RTX 3090 | 256 | 5.58 → 4.45、4.11 | 5.52 → 4.62、4.09 | 2.61 → 2.38、2.43 |
| RTX 4090 | 65 | 3.37 → 3.51、3.34 | 2.87 → 2.70、2.59 | 0.95 → 0.93、1.04 |
| RTX 4090 | 256 | 6.21 → 4.93、4.55 | 6.41 → 5.49、4.89 | 2.70 → 2.50、2.61 |
| RTX 5090 | 65 | 1.27 → 1.23、1.22 | 0.79 → 0.83、0.86 | 0.39 → 0.39、0.43 |
| RTX 5090 | 256 | 2.75 → 1.95、1.87 | 1.74 → 1.77、1.74 | 0.78 → 0.75、0.81 |

- **单台选哪种办法**：仿真器计费下，3090 和 4090 在批 ≤ 8 时选 CPU 分担（30 层在 CPU 上），批 ≤ 16 和不限时选反复读取；修正后一律选反复读取。5090 一律选反复读取。
- **主存 50 到 90 GB/s 对批 ≤ 8 和 ≤ 16 的倍数几乎没有影响**（变化不到 1%）：批达到 7 以上时，CPU 分担受 CPU 算力限制，不受主存限制。起作用的是 CPU 算力，所以 15.8 换用公开跑分后，批 ≤ 8 的倍数明显下降。主存只在单个或少数请求时起作用。
- **总线 26 而不是 24 GB/s**（不限批）：4090 的倍数为 0.83 / 2.25（修正后 0.81 / 2.02），3090 为 1.13 / 2.26（修正后 1.04 / 2.02）。所以在短输出、大量请求时，总线稍快就使两台 4090 各自独立更快。

### 15.8 台式机 CPU 改用公开跑分后的主结果

单台台式机的 CPU 和主存改为 1.54 TFLOP/s、64 GB/s，由 Core Ultra 9 285K 只用 CPU 跑 Phi-4 mini 的公开结果折合（来源同 15.7）。**这是一台机器、一个小模型，外推到 70B，没有直接实测。** 同一来源生成 256 个 token 的那组折合 73 GB/s。它使单机更强，对协作更不利。协作一侧不受影响。

**单个请求**（30 ms；首 token / 每 token，秒）：

| | 单台 | 两台协作 | 快多少倍 | 相等的单向时延 | 主存 50 / 80 / 90 GB/s 时的倍数 |
|---|---|---|---|---|---|
| RTX 3090 | 1.05 / 0.2571 | 0.88 / 0.1333 | 1.93 | 92 ms | 2.39 / 1.60 / 1.45 |
| RTX 4090 | 0.75 / 0.2521 | 0.58 / 0.1255 | 2.01 | 93 ms | 2.50 / 1.66 / 1.51 |
| RTX 5090 | 0.27 / 0.1090 | 0.58 / 0.1049 | 1.04 | 32 ms | 1.25 / 0.88 / 0.81 |

单台都由 CPU 承担放不下的层（3090 和 4090 为 29 层，5090 为 11 层）；只有 5090 在 50 GB/s 时反复读取略快（0.1313 对 0.1322 s）。5090 在主存约 67 GB/s 以上时单台更快，离主结果的 64 GB/s 很近，所以 1.04 倍应读作「差不多」。**更正（2026-12-20）**：三张已提交的表把 5090 在 50 GB/s 时的反复读取算成 0.1199 s、1.14 倍、38 ms，只按总线 56.3 GB/s 计费；从主存拷贝不可能快过主存，按两者较小值应为 0.1313 s、1.25 倍、43 ms。表保留原样，代码已改；重新生成时，`real_predictions_limits.txt` 只有这一行不同，`real_predictions_added.txt` 有六行不同，都只涉及 5090 在 50 GB/s 时，其中五行是单台同时跑两批的倍数，最多差 0.14。CPU 算力对单个请求没有影响，此时 CPU 受主存限制。

**两台电脑合计最多 N 条请求时的倍数**（可忍受档，30 ms）。格式为：仿真器值（按 3090、按 3060 系数修正的值）[协作实际同时服务的条数 : 两台单机合计的条数]，条数是仿真器值对应的负载。CPU 按 285K 自己的批处理跑分修正，系数用到批 256：

| | 最多 2 条 | 最多 8 条 | 最多 16 条 | 最多 32 条 | 最多 64 条 | 最多 128 条 |
|---|---|---|---|---|---|---|
| RTX 3090，65 个 token | 1.80（1.80、1.80）[2:2] | 1.55（2.28、2.34）[8:8] | 1.45（2.30、2.27）[16:16] | 1.91（1.81、1.76）[32:24] | 1.63（1.51、1.49）[60:64] | 1.19（1.13、1.30）[60:124] |
| RTX 3090，256 个 token | 1.89（1.89、1.89）[2:2] | 1.84（2.75、2.84）[8:8] | 1.98（2.97、2.90）[16:14] | 3.16（3.02、2.81）[32:24] | 3.28（2.76、2.51）[60:64] | 2.61（2.38、2.43）[60:96] |
| RTX 4090，65 个 token | 1.89（1.89、1.89）[2:2] | 1.59（2.40、2.47）[8:8] | 1.46（2.52、2.48）[16:16] | 1.98（1.99、1.92）[32:24] | 1.59（1.57、1.55）[64:64] | 1.07（1.01、1.04）[75:128] |
| RTX 4090，256 个 token | 1.98（1.98、1.98）[2:2] | 1.91（2.90、2.99）[8:8] | 2.06（3.34、3.25）[16:14] | 3.35（3.29、3.06）[32:24] | 3.50（3.22、2.94）[64:64] | 2.70（2.50、2.61）[70:106] |
| RTX 5090，65 个 token | 0.95（0.95、0.95）[2:2] | 0.83（0.97、1.00）[8:8] | 0.75（0.89、0.92）[16:16] | 0.63（0.61、0.62）[32:32] | 0.54（0.55、0.59）[64:64] | 0.45（0.44、0.48）[72:128] |
| RTX 5090，256 个 token | 1.02（1.02、1.02）[2:2] | 1.02（1.21、1.25）[8:8] | 1.08（1.25、1.30）[16:14] | 1.08（1.00、1.00）[32:32] | 1.11（1.07、1.13）[63:64] | 0.91（0.87、0.92）[72:128] |

**按批大小限制时的倍数**，格式相同。批相同不等于请求数相同：协作同时有 5 到 9 批在途，单台只有一批，所以前两列偏向协作，只作补充：

| | 批 ≤ 8 | 批 ≤ 16 | 都不限（各自最优） |
|---|---|---|---|
| RTX 3090，65 个 token | 2.31（2.97、2.81）[64:16] | 2.36（2.44、2.35）[60:24] | 1.19（1.13、1.30）[60:124] |
| RTX 3090，256 个 token | 3.90（3.91、3.59）[64:14] | 4.65（4.62、4.09）[60:24] | 2.61（2.38、2.43）[60:96] |
| RTX 4090，65 个 token | 2.36（3.18、3.01）[72:16] | 2.55（2.70、2.59）[75:24] | 0.95（0.93、1.04）[75:158] |
| RTX 4090，256 个 token | 4.28（4.36、3.99）[64:14] | 5.38（5.49、4.89）[70:24] | 2.70（2.50、2.61）[70:106] |
| RTX 5090，65 个 token | 1.27（1.23、1.22）[72:16] | 0.79（0.83、0.86）[72:32] | 0.39（0.39、0.43）[72:320] |
| RTX 5090，256 个 token | 2.69（1.95、1.87）[72:14] | 1.74（1.77、1.74）[72:32] | 0.78（0.76、0.82）[72:320] |

- **实际条数**：两边各自取满足时限的最优负载，不一定用满 N 条。最多 2 和 8 条时两边相同；16 到 64 条时相同或接近，例外是 3090 和 4090 在 32 条时单台用 12 条一批更快（协作 32 条，两台单机共 24 条）；最多 128 条时两边差别很大，不能称为「请求数相同」。
- **倍数在 32 到 64 条附近最高，请求再多就下降**（3090 和 4090；65 个 token 时，2 到 16 条之间还会略降）。请求少时，单台由 CPU 分担；批到 7 左右 CPU 受算力限制，单台的总吞吐停在 22 到 26 token/s，而协作继续上升；请求再多，单台改为反复读取，大批把读取摊薄，倍数下降。
- **误差偏向哪一边**：8 和 16 条时，修正使 3090 和 4090 的倍数上升，因为 CPU 和显卡在小批时都比仿真器慢，仿真器低估了协作。32 条以上和不限时，变化约为 −23% 到 +10%，方向不定：单台批虽大，但每步的时间主要花在总线上，不受修正影响；协作的批虽小，设备时间却是瓶颈。
- **哪些判断受修正影响**：4090 在 65 个 token、请求不限时约等于 1（0.93 到 1.04），两边没有实质差别。其余方向不变：3090 和 4090 的其他各格都大于 1；5090 在 65 个 token、按请求数比较时都不超过 1，在 256 个 token、请求不限时小于 1。
- **没有包括单台同时跑两批**。仿真器的默认调度器做不到，但真实程序可以，它使单台更强。包括它时，仿真器计费下的倍数为：

| | 2 | 8 | 16 | 32 | 64 | 128 | 批 ≤ 8 | 批 ≤ 16 | 不限 |
|---|---|---|---|---|---|---|---|---|---|
| RTX 3090，65 个 | 1.80 | 1.55 | 1.45 | 1.49 | 1.57 | 1.19 | 1.76 | 1.57 | 1.19 |
| RTX 3090，256 个 | 1.89 | 1.84 | 1.98 | 2.34 | 3.01 | 2.61 | 2.80 | 3.01 | 2.61 |
| RTX 4090，65 个 | 1.89 | 1.59 | 1.46 | 1.49 | 1.53 | 1.07 | 1.75 | 1.61 | 0.95 |
| RTX 4090，256 个 | 1.98 | 1.91 | 2.06 | 2.45 | 3.21 | 2.70 | 3.05 | 3.43 | 2.70 |
| RTX 5090，65 个 | 0.95 | 0.83 | 0.71 | 0.63 | 0.54 | 0.45 | 0.82 | 0.70 | 0.39 |
| RTX 5090，256 个 | 1.02 | 1.02 | 1.08 | 1.08 | 1.11 | 0.91 | 1.72 | 1.54 | 0.78 |

- **主存争用**：主表的两种单台做法不会同时从主存重读和计算。单台同时跑两批时，总线重读和 CPU 会争用主存，这里没有计入，所以上面这张小表对单台偏乐观。
- **没有计入**协作的故障风险和网络费用，它们都对协作不利。

**可检验预测**：(1) 表中各设备单个请求的首 token 和每 token 时间，相对误差应小于 1%；(2) 最优负载和总吞吐，以及协作的倍数 1.19 / 2.61（3090）、0.95 / 2.70（4090）、0.39 / 0.78（5090）；(3) 两台 4090 与一台 M5 Pro 的交点在单向 36 ms，与单台 4090 的交点在 101 ms（主存 60 GB/s）或 93 ms（15.8）；(4) 405B 的每 token 时间对单向时延是直线，斜率等于台数，五台 M5 Pro 在 34 ms 处越过 1 s；(5) 批限 8 和 16 的倍数是 15.7 箭头左边的值，15.8 的倍数是每格的第一个值。修正后的值仿真器不会给出，只能与真实系统比较。

### 15.9 与正式结果的比较（2026-12-20，看到结果之后写）

正式结果 `r1-one-request`、`r1-larger-model`、`r1-host-memory`（提交 a8eefa7；`r1-host-memory` 后来从 f76debc 重跑）。命令：`uv run python docs/theory/compare_real.py`。这里比较的是理论和仿真，不说明仿真与真实设备是否一致。

- **预测与仿真一致**：首 token 和每 token 时间的最大差异为 0.39%（单台 4090，主存 90 GB/s；用表中舍入后的数算是 0.40%）。不含由 CPU 承担一部分层的台式机时，最大差异为 0.02%。
- **0.39% 的来源**：主要是 CPU 启动一个算子的固定开销。预测用 5 µs，仿真中 CPU 沿用显卡的 2.3 µs，29 层乘 9 个算子共差 0.70 ms，占 0.37%；其余 0.02% 是因为预测取 64 步、运行取 8 步。两项都改成与仿真相同后，差异小于 0.001%。两个值都是假设，这个差别不影响任何结论。
- **张量并行的首 token 比公式高 36% 到 95%**：差距来自传输项。公式假设每条消息独占链路，两个方向同时传。仿真中各设备步调错开：两台时，同一方向的两条消息总是重叠，分享同一条上行链路，另一方向空着，所以 640 次传输每次都用了约两倍时间，差距等于传输项的 0.98 倍。四台时只有一部分重叠，为 0.77 到 0.81 倍。每 token 时间只差 0.4% 以内，因为那时传的字节很少。真实程序若让设备同步收发，首 token 会接近公式值；即使如此（两台 4090 为 5.6 s，流水并行为 0.22 s），张量并行仍慢得多。
- **每 token 时间花在哪里**（30 ms，仿真）：

| | 合计 | 读内存 | 距离时延 | 每跳 7 ms 软件 | 传字节 | 算子启动 |
|---|---|---|---|---|---|---|
| 4 × M4 16 GB | 0.550 s | 0.386（70%） | 0.120（22%） | 0.028（5%） | 0.004（1%） | 0.012（2%） |
| 3 × Orin NX 16 GB | 0.808 s | 0.682（84%） | 0.090（11%） | 0.021（3%） | 0.003（0.3%） | 0.012（1.5%） |
| 2 × M6 32 GB | 0.329 s | 0.242（73%） | 0.060（18%） | 0.014（4%） | 0.001（0.4%） | 0.012（4%） |
| 1 × M5 Pro 64 GB | 0.138 s | 0.133（96%） | 0 | 0 | 0 | 0.005（4%） |
| 2 × RTX 4090 | 0.125 s | 0.049（39%） | 0.060（48%） | 0.014（11%） | 0.001（1%） | 0.002（1%） |

  小设备协作的瓶颈是读内存，不是网络：去掉全部网络时间后，三组仍为 0.398、0.694、0.254 s，是一台 M5 Pro 的 2.9、5.0、1.8 倍。两台台式机则相反，网络占一半以上。时延到 100 ms 时，四台 M4 的网络时间也会超过一半。
- **尚未比较**：prompt 1024 的结果没有事先的预测，不算盲测。

**多请求和总线速度**（`r2-many-requests`、`r2-bus-speed`，运行用提交 a8eefa7）。命令：`uv run python docs/theory/compare_real.py --loads`，约 15 秒。

- **每个负载都一致**：跑通的 476 个负载（70 个是总线研究，其中一部分与主研究设置相同），首 token 最多差 0.13%，总吞吐最多差 0.35%。0.35% 仍来自由 CPU 承担一部分层的台式机，原因同上。总线重读的 79 个负载差异小于 0.01%。
- **内存判断一致**：13 个运行因内存不足停止（`CAPACITY_BLOCKED`），全部是公式判为放不下的；公式判为放得下的全部跑通。它们都是两台 3090 或 4090、输出 256、合计至少 72 条请求的情形。
- **最优负载**：运行前指定的最优负载，在 216 次比较中全部与仿真找到的相同，其中 78 次是两边都没有负载满足时限。15.8 的主表单独核对（54 行，两台协作与单台各一个最优）：只有两处不同，都是 5090 单台、请求不限时：仿真的最优批为 172（65 个 token）和 171（256 个），表中为搜索上限 160。吞吐分别高 0.7% 和 0.8%，协作的倍数由 0.39 / 0.78 变为 0.39 / 0.77。更大的批会使首 token 超过 30 s。
- **这项检验的限度**：实验只跑预测的最优负载和它的相邻负载，所以不能直接排除远处有更好的负载。间接的依据是：公式在批 1 到 189 的所有已跑负载上误差不超过 0.35%，而搜索覆盖了更大的范围，所以远处的负载即使更好，也只应好这个量级。
- **倍数**：30 ms 时，仿真与 15.8 表中的 54 个倍数最多相差 0.01。总线为 26 GB/s、请求不限时，4090 为 0.83 / 2.25，与预测相同。
- **单向 100 ms**（15.8 的表没有这一档；总吞吐，协作对两台各自独立，请求不限）：4090 为 0.81 / 1.80 倍（65 / 256 个 token），3090 为 1.03 / 1.84，5090 为 0.32 / 0.52。即时延升到 100 ms 时，4090 的短输出由持平变为协作更慢，长输出仍然更快。此时没有任何一组协作能达到可交互档。这些是仿真值，不含批处理修正。

**为什么 4090 协作能超过两倍，而 5090 不能**（两台电脑合计最多 64 条请求，30 ms，仿真；搬运量由公式算出。比较对象是同样两台各自独立，不是一台）。一步是指给每条在途请求各生成一个 token：

| | 协作：全部 prompt / 一步 | 各自独立：全部 prompt / 一步 | 独立时一步中搬运权重 | 倍数 |
|---|---|---|---|---|
| RTX 4090，65 个 token | 25.5 s / 0.148 s | 6.2 s / 0.771 s | 17.2 GB，93% | 1.59 |
| RTX 4090，256 个 token | 25.5 s / 0.148 s | 6.2 s / 0.845 s | 18.9 GB，93% | 3.50 |
| RTX 5090，65 个 token | 24.8 s / 0.121 s | 5.6 s / 0.185 s | 8.5 GB，82% | 0.54 |
| RTX 5090，256 个 token | 24.6 s / 0.116 s | 5.7 s / 0.217 s | 10.3 GB，85% | 1.11 |

协作不是让两台机器算得更快，而是省掉一项工作：两张卡合起来放得下整个模型，不必每步从主存搬运权重。4090 因此每步快 5.2 到 5.7 倍。代价是 prompt 要经 100 Mbit/s 上行传输，多花约 19 s；输出越长，这笔代价摊得越薄。5090 显存更大、总线更快，每步只快 1.5 到 1.9 倍，大多抵不过这笔代价。合计 8 条时单台由 CPU 分担放不下的层，不搬运，但道理相同。

**主图上哪些倍数可信**：每格是仿真值与两种批处理修正值（15.8）的最小到最大，数字取自 `real_predictions_limits.txt`：

| | 最多 8 条 | 最多 64 条 | 最多 128 条 |
|---|---|---|---|
| RTX 3090，65 个 token | 1.55 – 2.34 | 1.49 – 1.63 | 1.13 – 1.30 |
| RTX 3090，256 个 token | 1.84 – 2.84 | 2.51 – 3.28 | 2.38 – 2.61 |
| RTX 4090，65 个 token | 1.59 – 2.47 | 1.55 – 1.59 | 1.01 – 1.07 |
| RTX 4090，256 个 token | 1.91 – 2.99 | 2.94 – 3.50 | 2.50 – 2.70 |
| RTX 5090，65 个 token | 0.83 – 1.00 | 0.54 – 0.59 | 0.44 – 0.48 |
| RTX 5090，256 个 token | 1.02 – 1.25 | 1.07 – 1.13 | 0.87 – 0.92 |

- **方向可信**：3090 和 4090 在 8 和 64 条时协作更快；256 个 token 时，128 条也更快。5090 在 65 个 token、64 和 128 条时协作更慢。
- **只能说差不多**：4090 在 65 个 token、128 条时（总线为 26 GB/s 时是 1.00）；5090 在 256 个 token 时的三格，以及 65 个 token、8 条时。3090 在 65 个 token、128 条时只有小幅优势。
- **大小不可信到小数**：8 条时仿真值是最低的一端；64 和 128 条、256 个 token 时，4090 和 3090 的仿真值是最高的一端，应说「约 3 倍」，不说 3.50。
- **范围没有包括的**：设备速度本身的误差、总线速度、主存速度，以及单台同时跑两批（64 条时使 4090 的仿真值由 3.50 降到 3.21，由 1.59 降到 1.53）。修正系数来自 3090 和 3060 上的小模型，用到 4090 和 5090 是近似。

**界面说明，为什么协作能超过两倍（英文）**：*Sharing does not make the computers faster; it removes work. An RTX 4090 cannot hold the whole model, so with 64 requests on two computers each one working alone spends about 93 percent of its time copying the missing part from main memory, again for every token. Two cards together hold the whole model and skip that copying. This is why, with long answers, sharing can be more than twice as fast as the same two computers working separately. An RTX 5090 has more memory and copies faster, so there is less to save, and sending the prompts over the internet often costs more than sharing gains.*

**界面说明，批处理误差（英文）**：*The simulator is inaccurate when many requests are processed together. After correcting for published measurements, sharing two RTX 4090 or 3090 desktops is still faster at 8 and at 64 requests, and at 128 requests when answers are long: about 2.5 to 3.5 times as fast at 64 requests with 256-token answers. With 65-token answers and 128 requests, two RTX 4090 desktops are about equally fast either way. Two RTX 5090 desktops gain little at best, and with short answers and many requests they are clearly slower when sharing.*

**界面说明（英文）**：*These devices use speeds worked out from published benchmarks of a 7B model. Tested on 25 published 70B results that were not used for this, the predicted generation speed was off by 9 percent on average and by 53 percent at worst. The main finding is that one computer with enough memory beats several small ones: a single 64 GB Mac mini answers faster than two, three or four small devices sharing the model. The main reason is memory speed, not the network. Every token requires reading the whole model from memory, one device after the other, and that Mac mini reads about 2 to 5 times as fast as the small devices. Even without any network delay they would be slower. Two desktops with RTX 4090 cards answer one request about twice as fast as one of them alone (1.5 to 2.5 times, depending on that desktop's main memory), but only 10 percent faster than that Mac mini. With RTX 5090 cards, sharing brings little or nothing.*

**界面说明，多请求（英文）**：*Two RTX 4090 desktops sharing the model serve up to 64 simultaneous requests about 1.5 to 3.5 times as fast as the same two working separately. With more requests and short answers the two ways are about equal, because a lone desktop can then spread the cost of re-reading the model over a large batch. The simulator is too optimistic about large batches. Correcting for published measurements lowers the totals by up to about a third. It leaves that case about equal and does not change which side wins in the others.*

**界面说明，405B（英文）**：*A model of 405 billion parameters fits on none of the small computers studied, so sharing is the only way for them to hold it. The model predicts about one token per second, too slow for conversation. Two published results for a model of this size were 20 to 30 percent slower than the same method predicts, so real systems may well be slower still. Adding more devices does not help: they work one after another, and each adds a network crossing. Models that read only a small part of their weights for each token could behave very differently, but this simulator cannot represent them.*

## 16. 专家混合模型（MoE）：每个 token 只读一部分权重时，共享是否划算（盲测）

脚本 `moe.py`，全部数字在 `moe_predictions.txt`。写下时没有任何 MoE 仿真运行。设备速度、网络和每跳 7 ms 软件开销与 R1 至 R3 相同，没有为 MoE 改动。下文时延都指单向时延，每 token 时间对应一个请求、256 个 token 的提示。

审查后（#579）改正了 16.1 – 16.3、16.5 – 16.7 的说法；预测数值没有改，`moe_predictions.txt` 仍是提交时的样子。下文「仿真值」指用原设备速度算出的时间；「修正值」指把设备时间乘以最慢的公开结果：专家在主存的台式机乘 1.7，其余乘 1.5。gpt-oss 的比较和 16.5 的批处理误差由 `moe.py --both` 算出，其他修正值由同一脚本的 `request(…, slow=1.7 或 1.5)` 算出。锁定的表和 `moe.py` 的默认输出对前一类台式机用 1.47 – 1.61，因为它们写于找到第二台公开测量的台式机（1.69 倍）之前；两处不同时，以本节的 1.7 为准。仿真值与修正值给出的先后不一致时，结论是**无法判断**。

### 16.1 结论

1. **一台机器放得下模型时，跨地区共享不划算**（gpt-oss-120b，59 GiB）。30 ms 时，各组每 token 0.078 – 0.293 s。放得下它的小型单机中，台式机为 0.018 – 0.024 s（修正值 0.030 – 0.040 s），Strix Halo 和 AGX Orin 为 0.022 – 0.028 s（修正值 0.032 – 0.042 s）。仿真值和修正值下都是单机快。**同一栋楼内（0.2 ms）**，结果取决于每跳的软件时间。16.3 列出的组合中，7 ms 时多数无法判断或单机更快，因为仿真值与修正值常给出相反的先后；3 ms 时多数是共享更快。
2. **没有一台小机器放得下时，MoE 使共享第一次达到可交互的速度**（Qwen3-235B，132 GiB）。30 ms 时，2 台 Strix Halo 为 0.148 s，3 台 M5 Pro 为 0.163 s；同样大小的稠密模型在 2 台 Strix Halo 上要 0.75 s。每 token 不超过 0.2 s 的条件是时延低于约 56 ms 和 43 ms；按修正值是 38 ms 和 34 ms。两台台式机（部分专家在主存）为 0.158 – 0.180 s，修正值 0.216 – 0.254 s，所以能否达到 0.2 s 无法判断。
3. **DeepSeek 级（377 GiB，近似）只在近距离可交互**。最好的小机器组是 4 台 Strix Halo：5 ms 时 0.161 s，30 ms 时 0.261 s；0.2 s 的时延上限是 16 ms，修正后约 2 ms。
4. **瓶颈由内存变为网络**。30 ms 时，网络占 gpt-oss 各组时间的 73% – 96%。因此台数少、单台内存大的组更好，这与「很多台小设备」的设想相反。
5. **真正的竞争者是一台内存大的机器**。M5 Ultra 512 GB 单机运行 Qwen3 预测为 0.018 s，约为 30 ms 时最好共享组的 8 倍快（两边都用修正值时约 7 倍）。共享的理由只能是「手里已有这些机器」，不是速度。

### 16.2 模型与参数对应

一个 MoE 层一步读取的权重：

$$B(n)=\underbrace{b_o\,[\,2h(q+v)+3\,s\,h\,w\,]/8}_{\text{每步都读}}+\underbrace{D(n)\cdot 3hw\,b_e/8}_{\text{被选中的专家}},\qquad D(n)=E\left[1-\left(1-\tfrac{k}{E}\right)^n\right]$$

前 $L_d$ 层没有专家（只有 DeepSeek 有，$L_d=3$），每层每步固定读 $b_o\,[\,2h(q+v)+3hf\,]/8$，与 $n$ 无关。

一台机器持有 $L_s$ 层时，耗时为 $9L_s\lambda+\max(\text{FLOP}/F,\ \text{字节}/M)$。$m$ 台机器每 token 有 $m$ 次跨机，每次为 $d+7\text{ ms}+\text{字节}/C$。

| 符号 | 仿真器字段 |
|---|---|
| $h$；$q$；$v$ | `hidden`；`heads × head_dim`；`kv_heads × head_dim` |
| $E,\ k,\ w,\ s$ | `experts`，`experts_per_token`，`expert_intermediate`，`shared_experts` |
| $L_d,\ f$ | `dense_layers`，`intermediate` |
| $b_e,\ b_o$ | `expert_bits`，`weight_bits` |
| $n$ | 一步处理的 token 数：首 token 时为 批 × 提示长度，之后为 批 |
| $F,\ M,\ \lambda$ | 设备的 FLOP/s、字节/s、每个算子的启动时间 |

另外计入**输出层**：每步读 $h\times$ 词表（`vocab`），用它自己的位数（`output_bits`，8.5 或 6.56）。不加它，gpt-oss 每 token 会少读约 17%，Qwen3 和 DeepSeek 约 4%。

**已核对**：对三个模型、批 1 和 4，仿真器构建出的算子（只构建，没有运行）与本节公式相比，运算量相同，字节数相差不到 0.02%，存储量一致。

**对不上的地方**：
- 仿真器把输入词嵌入存在第一台的显卡上，`moe.py` 把它放在主存。对表中各组，移到主存的层数不因此改变。表中「GiB free」因此与仿真器不同：单台 RTX 3090 运行 gpt-oss 时表中为 1.4，按仿真器的算法为 0.85。
- 路由器不在模型里，它按 32 位存放，每步固定少算一份。每步 1 个 token 时占读取量的 1.4% – 2%；token 越多占比越小，处理 256 个 token 的提示时约为 0.1%。
- DeepSeek 压缩 KV，仿真器不能表达。近似为 128 个头、每头 96 维、4 个 KV 头：注意力权重少 3%，KV 多三分之一，注意力运算少 40%。
- gpt-oss 隔层使用只看最近 128 个 token 的注意力，这里都按看全部上下文计算，因此略微多算。在 320 个 token 以内，KV 占读取量不到 1%，影响可忽略；上下文很长时不可忽略。
- 每层的固定启动时间取自稠密模型，假设 MoE 层与之相同。16.4 说明它偏小。

### 16.3 gpt-oss-120b 的等价时延（近似）

共享组与单机一样快时的单向时延，ms；时延更低时共享快，负数表示单机总是更快。每格为「仿真值 / 修正值」。`moe_predictions.txt` 里的同类表用的是 1.61，这里用 1.7。

| 共享组 对 单机 | 每跳软件 7 ms | 每跳软件 3 ms | 0.2 ms 时谁快（7 ms；3 ms） |
|---|---|---|---|
| 2 台 RTX 5090 对 1 台 RTX 5090 | 0.2 / 5.6 | 4.2 / 9.6 | 仿真值持平，修正值共享快；共享快 |
| 3 台 RTX 3090 对 1 台 RTX 3090 | −1.2 / 3.4 | 2.8 / 7.4 | 无法判断；共享快 |
| 3 台 RTX 4090 对 1 台 RTX 4090 | −1.1 / 3.5 | 2.9 / 7.5 | 无法判断；共享快 |
| 2 台 RTX 4090（共 8 层专家在主存）对 1 台 RTX 4090 | −1.2 / 2.9 | 2.8 / 6.9 | 无法判断；共享快 |
| 2 台 M5 Pro 对 1 台 AGX Orin | −0.5 / 2.8 | 3.5 / 6.8 | 无法判断；共享快 |
| 2 台 M5 Pro 对 1 台 Strix Halo | −3.6 / −1.9 | 0.4 / 2.1 | 单机快；共享略快 |
| 2 台 M5 Pro 对 1 台放宽到 60 GiB 的 M5 Pro | −7.0 / −7.0 | −3.0 / −3.0 | 单机快；单机快 |
| 2 台 Strix Halo 对 1 台 Strix Halo | −7.0 / −7.0 | −3.0 / −3.0 | 单机快；单机快 |

0.2 ms、每跳 7 ms 时的每 token 时间（仿真值 / 修正值）：2 台 5090 为 0.0178 / 0.0195 s，1 台为 0.0179 / 0.0303；3 台 3090 为 0.0278 / 0.0309，1 台为 0.0238 / 0.0404；3 台 4090 为 0.0270 / 0.0296，1 台为 0.0231 / 0.0393。

**先后为什么会反过来**：单台台式机必须把 18 – 23 层的专家放在主存里，这部分占它 80% 以上的时间，而误差最大的正是这部分。两台公开测量过的台式机都比仿真值慢 1.47 – 1.69 倍，所以修正值更接近实测，同一房间内共享略快的可能性较大。但共享组本身没有实测，因此仍写「无法判断」。

到 30 ms，表中所有组与所有单机的比较，仿真值和修正值都是单机快。同类台式机之间，打平的时延最多为 5.6 ms（每跳 7 ms）或 9.6 ms（每跳 3 ms）。

**一台就放得下、又不用主存的机器**，加上同种机器没有收益：多加一台只多出跨机时间，这一点在本模型内已证明（读取总量不变，跨机时间为正）。放宽到 60 GiB 的单台 M5 Pro 预测为 0.0147 s，首 token 0.22 s，只剩 1.0 GiB。

### 16.4 与公开结果的核对（没有用来拟合）

| 对象 | 预测速度 / 公开速度 |
|---|---|
| 大型 Mac 单机（M2、M3、M5 Ultra），10 组生成速度 | 0.97 – 1.23 |
| Strix Halo 单机，gpt-oss 20b 与 120b | 1.07 – 1.08 |
| RTX 4090、3090、5090，gpt-oss-20b | 1.21、1.42、1.50 |
| RTX 3090 台式机，24 – 32 层专家在主存 | 1.47 – 1.61 |
| RTX 4090 台式机（Core i5-13400F，内存型号未说明），28 与 36 层专家在主存；预测表提交后才找到 | 1.69 |
| 4 台 Strix Halo，gpt-oss-120b；DeepSeek-R1 Q2 | 0.74；1.30 |
| 提示处理，Mac；RTX；Strix Halo | 1.1 – 1.7；2.1 – 3.8；3.8 – 6.9 |

M5 Ultra 的三个公开速度在计算之前我已经看到，所以不是盲测；它的设备参数只用 7B 稠密跑分反推。其中 Qwen3 的速度来自 MLX，不是 llama.cpp。来源：gpt-oss-120b（142，llama.cpp）和 Qwen3（46，MLX）出自 vsesmart.cz 的评测，生成 128 个 token，从空上下文开始；gpt-oss-20b（201.8，llama.cpp）出自数据集 tristanbes/m5-ultra-llm-bench，提示和已有上下文都是 512 个 token。网址在 `moe.py`。

**系统误差**，没有通过改设备参数掩盖：
- 生成速度几乎总是偏乐观。设备时间实际约为预测的 1.0 – 1.5 倍，多出的时间每层约 30 – 120 µs。原因没有证据，可能是专家选择和零散读取。
- 专家放在主存时，每层实际约需 1.25 – 1.5 ms，预测 0.84 ms，即 1.5 – 1.8 倍。因此**台式机用主存的结果最不可靠**，应读修正后的数字，范围上端取 1.7 倍。依据是三台机器（`moe.py --offload`，反推值，属近似）：
  - RTX 3090 + Core Ultra 7 265K：1.25 – 1.43 ms，由每次测量的总时间反推。
  - RTX 4090 + Core i5-13400F：1.41 – 1.51 ms。
  - RTX 4060 笔记本 + Core i7-14700HX：1.29 – 1.48 ms，由设置相同的 20b 与 120b 两次测量之差得出。
- **更正**：`moe_predictions.txt` 中「每多一层 1.66 ms」不能用。那五次测量在增加层数的同时也增大了批设置（2048 到 16384），设置相同的只有 25 与 26 层，而两者之差小于测量误差。该表按提交时的样子保留。
- **原因**：更可能是处理器读取并计算专家的速度低，而不是显卡与处理器之间的交接。4090 那台机器不用显卡时为 9.41 token/s，折合 33 – 36 GB/s；按这个速度，一层专家要 1.49 – 1.59 ms，已经能解释全部时间，没有给交接留下余量。这只来自一台机器，不能证明 265K 那台也是如此。后者不用显卡时若约为 17.5 token/s，原因是交接；若约为 11 token/s，原因是处理器一侧。没有找到这个测量。
- 首 token 时间偏乐观得多，只能当下限。
- 7 ms 每跳偏大。公开的多机结果折算为每跳约 2 – 5 ms（稠密和 MoE 一致；DeepSeek-V3.1 那组为 −2.4 和 0.2，因为它的单机成绩反常地慢）。30 ms 时这使每跳时间最多少约七分之一，只在同一房间里会改变结论。

### 16.5 批处理：$D(n)$ 在什么条件下是上界

设专家 $i$ 被一个 token 选中的概率为 $p_i$，$\sum_i p_i=k$。

**平均而言是上界（已证明）。** 条件：各请求独立，来自同一个请求群体，即它们的主题独立同分布；每个请求可以有自己的主题，给定主题后，它的各 token 对专家的选择**独立同分布**。生成阶段每步每个请求只有一个 token，所以只需要前一半条件；后一半只在处理提示时需要。
- 各 token 分布相同且独立时，$\mathbb E[D]=\sum_i[1-(1-p_i)^n]$。函数 $1-(1-p)^n$ 是凹的，由 Jensen 不等式，$\mathbb E[D]\le D(n)$，等号在均匀时成立。
- 请求有不同主题时，设每个请求有 $\ell$ 个 token，共 $R$ 个请求，$n=R\ell$。专家 $i$ 没有被用到的概率为 $\left(\mathbb E_T[(1-p_i(T))^\ell]\right)^R\ge(1-\bar p_i)^{n}$（$x^\ell$ 是凸的），$\bar p_i$ 为对主题的平均。再用上一条即得。
- 同一 token 内 $k$ 个选择之间的相关不影响结论。

所以「用户的主题各不相同」本身不会使**平均值**超过公式：随机到来的请求有时相似，有时不同，平均后不超过。

**对某一批固定的请求不是上界。** 若这批请求的主题恰好互不相同，真实数目可以超过公式。例：$E=2,k=1$，两个 token 总选不同的专家，真实为 2，公式为 1.5。有意把不同主题的请求编成一批，或同一请求内的 token 各自偏向不同的专家时，也是如此。只要求 token 可交换也不够：两个 token 随机互换地选不同的专家，仍是 2。这时只有

$$D\le\min(E,\,nk)\;<\;\frac{e}{e-1}\,D(n)\approx1.58\,D(n)\qquad\text{（已证明）}$$

后一个不等式来自 $1-(1-k/E)^n\ge1-e^{-nk/E}\ge(1-1/e)\min(1,nk/E)$。

每步读取的总字节数最多会比公式多多少：

| 每步 token 数 | 4 | 16 | 64 |
|---|---|---|---|
| gpt-oss-120b，任何情况下的极限 | 4% | 24% | 15% |
| Qwen3-235B，极限 | 9% | 53% | 2% |
| DeepSeek，极限 | 4% | 24% | 15% |
| 例子：请求平均分给 8 个主题（4 个 token 时为 4 个不同的主题），每个 token 九成的选择落在本主题的八分之一专家内 | 3 – 7% | 7 – 12% | 1 – 3% |

极限要求 token 之间完全避开对方的专家。例子中的主题集中程度是假设，没有实测依据。每步 1 个 token 时没有误差，所以本节其余单请求的每 token 时间不受影响。

**反方向的误差**：热门程度不均匀时公式多算。$E=128,k=4$，热门程度按 $1/\text{名次}$ 分布时，16 个 token 用到 33.5 个专家，公式给 51.0。

每步读取量是同样大小稠密模型的几分之一：

| 每步 token 数 | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| gpt-oss-120b | 1/17.7 | 1/7.0 | 1/2.4 | 1/1.1 |
| Qwen3-235B | 1/11.0 | 1/4.0 | 1/1.5 | 1/1.0 |
| DeepSeek | 1/18.7 | 1/7.2 | 1/2.4 | 1/1.1 |

4 个 token 时优势已失去约六成，16 个时失去约 86%，64 个时基本没有了。这说的是与稠密模型相比的读取优势，不是说批处理没有用：每步的读取仍由全批分摊。

### 16.6 可检验的预测，以及什么结果会推翻它

| 量 | 预测 | 推翻它的结果 |
|---|---|---|
| 每 token 时间随单向时延 $d$ | 直线，斜率恰为台数 | 斜率不等于台数 |
| 同一组、同样位数和输出层时的每 token 时间 | 与 `moe_predictions.txt` 相差 2% 以内 | 超过 5%：先查位数、启动时间的计法和放进主存的层数 |
| gpt-oss，30 ms | 每一组都慢于每一台放得下它的单机，仿真值和修正值都如此 | 任何一组更快 |
| gpt-oss，0.2 ms，每跳 7 ms | 只针对仿真值：2 台 5090 与 1 台持平（0.0178 对 0.0179 s），其余同类机器都是单机快。对现实无法判断（16.3） | 仿真中 2 台或 3 台 3090、4090 快于 1 台同类机器 |
| 同上，每跳 3 ms | 5090 和 3090、4090 的组都快于同类单机，仿真值和修正值相同；统一内存的组慢于同类单机 | 方向相反 |
| Qwen3，30 ms | 2 台 Strix Halo 0.148 s，3 台 M5 Pro 0.163 s，都低于 0.2 s | 任一组高于 0.2 s |
| DeepSeek，30 ms | 没有一组低于 0.2 s | 任何一组低于 0.2 s |

真实世界里会推翻结论 2 的，是在约 30 ms 的链路上实测两三台这类机器，每 token 时间明显高于 0.19 s。

**启动时间的计法**：一层的专家移到主存后，该层由一个显卡算子变成两个算子。显卡的总启动时间应为 $(9L_s-2r)\lambda$，处理器为 $2r\times5$ µs，$r$ 为移走的层数。仿真器给这台机器的 $r+1$ 个显卡算子收同样的启动时间，所以实验配置把总数平分：每个收 $(9L_s-2r)\lambda/(r+1)$（`experiments/moe_studies.py` 的 `staged_launch`），每个处理器算子收 $2\times5$ µs。若每个显卡算子都按 $9L_s\lambda$ 收费，启动时间会多算约 $r$ 倍。

**放得下的台数**：DeepSeek 按整层分配时，24 GB 显卡的台式机要 6 台，5090 要 5 台；5 台 24 GB 的放不下。

### 16.7 没有做的

没有给批处理下的总吞吐预测；没有计算网络不稳定时的 MoE；没有考虑把热门专家留在显卡、按专家而不是按层分配机器；没有量化降低位数对回答质量的影响。192 GB 主存的单台台式机（Qwen3 为 0.113 – 0.126 s，修正值 0.193 – 0.215 s）是假设的机器，只说明「加内存」是共享的竞争方案。

**界面说明（英文）**：*A mixture-of-experts model reads only a small part of its weights for each token, so the devices finish much sooner and the network becomes the main delay. If one computer can hold the model, as with gpt-oss-120b, use that computer: sharing over the internet is several times slower. Within one building the two can be close. A few groups, mainly desktops whose graphics card is too small for the model, may then be somewhat faster than one machine, but the simulation cannot settle this: it is least accurate for a desktop that keeps part of the model in main memory. If no small computer can hold the model, as with Qwen3-235B, sharing becomes usable for conversation: two or three computers with a lot of memory are predicted to need about 0.15 to 0.19 seconds per token at 30 ms delay. A dense model of the same size would need about 0.75 seconds. Few large computers work better than many small ones, and a single computer with enough memory is still much faster.*

**界面说明，可信程度（英文）**：*These figures use device speeds worked out from dense models. Checked against published speeds of mixture-of-experts models, the devices need up to 1.5 times as long as predicted, and desktops that keep experts in main memory about 1.5 to 1.7 times as long. The time to the first token is too optimistic by more, so read it as the best case.*

**界面说明，批处理（英文）**：*Different requests use different experts. The more requests run together, the more of the model must be read in each step: with 16 tokens per step most of the advantage over a dense model is gone, and with 64 almost all of it. The simulator assumes that all experts are equally popular. On average over many independent requests, this can only overstate the reading. One particular batch of very different requests can read more than simulated: at most about 9 percent more with 4 tokens per step, 53 percent with 16 and 15 percent with 64.*

## 17. 很多请求同时用一个切分的 MoE 模型：总速度、每用户速度与用电的边界（R5，盲测）

脚本 `many_users.py`（分析；`--points` 锁定表；`--check` 自检），锁定的预测在 `many_users_predictions.txt`。写下时没有任何 R5 运行。模型是 Qwen3-235B-A22B（132 GiB），设备速度、链路和每跳 7 ms 软件开销与第 16 节相同；4 组机器是 8×RTX 4090、8×RTX 5090、4×Strix Halo、4×Mac mini M5 Pro。除非另外说明，每个请求占 2048 个 token 的上下文，上行 100 Mbit/s，时延是单向的。括号内的「修正值」把设备时间乘以最慢的公开结果（生成 1.5；提示 3.8、6.9、1.7，依次为 RTX、Strix Halo、Mac）。

### 17.1 结论

1. **「时延只限制每个用户，不限制总量」只在内存放得下足够多请求时成立。** 8×4090 只放得下 142 个请求；要填满 100 ms 的流水线，至少要 320 个。所以它的总速度从同一房间的 833 token/s（修正值 591）降到 30 ms 的 425（382）和 100 ms 的 161（160）。内存大的机器受影响小得多：4×Strix Halo 是 707、564、502（481、414、376）。
2. **每个用户的速度有硬上限，加机器只会更慢。** 8 台时，单向时延超过约 15 ms 就不可能达到 5 token/s；4 台是 24 – 30 ms。1 token/s 在约 115 ms（8 台）和 225 ms（4 台）以内可行。
3. **提示会占用上行带宽，这是粗略估算里漏掉的主要限制。** 在机器之间的每条链路上，一个请求要传 $p+m-1$ 个 token 的隐状态（最后一个输出 token 只以 4 字节返回第一台），而 100 Mbit/s 每秒只能传 1526 个。1000 输入、500 输出时，输出不超过 509 token/s，与机器多少、多快无关。
4. **用电费用能否低于 API 价格**（30 ms，提示计入，电价 0.194 美元/kWh；功率部分是假设值）。对照价是最便宜的一档，即 DeepInfra 的 flex：请求最多可能等 10 分钟，忙时会被拒绝。对同一家的标准档，下面的比值都乘以 0.8。价格对应 FP8 模型，我们用 4 位文件，没有比较回答质量。
   - Mac mini 组：低于。内存放满时是 0.12 – 0.27 倍，每用户约 1 token/s；18 个请求时（修正值）是 0.57 – 0.63 倍，每用户约 3 token/s，首 token 在 30 s 内。
   - 两个 RTX 组：取决于等待时怎样计功率。始终按满载计时，任何负载都高于 flex 档：5090 组最低 1.16（修正值 1.29），4090 组最低 1.37（1.50）。只在计算时按满载计时，5090 组内存放满（53×6）是 0.51 – 0.74；4090 组还要看负载和设备速度：48×3 是 0.73（修正值 1.04），12×12 是 0.63（0.87）。
   - Strix Halo 组：内存放满时，修正值对 flex 档未定（0.85 – 1.03），对标准档低于（0.68 – 0.82）；首 token 不超过 300 s 时，修正值对两档都高于。
   - 同一房间的 RTX 组低于；100 ms 时 4090 组始终按满载计是 2.25 倍以上。
5. **能效比不上繁忙的数据中心。** 30 ms、内存放满时，Mac mini 组每个输出 token 用 1.4 – 2.1 J（只在计算时按满载计；始终按满载计是 2.0 – 2.9 J），是整机用电。ML.ENERGY 对同一模型的测量只算显卡，并且随同时的请求数变化很大：8 个请求 6.5 – 11.4 J，256 个 0.50 – 1.09 J，最低 0.24 J（BF16，4×B200，上限 4096 个请求）。按 2.33 的估计系数（1.95 – 2.76）折算到整个机房，256 个请求时是 1.2 – 2.5 J，与 Mac mini 组放 275 个请求时相近；最低值折算后约 0.6 J。所以差距来自数据中心能把几千个请求合在一起。两边的请求长度和模型位数不同，这里只能比较量级。

负责人的粗略数字（只算生成）方向正确：8×4090 在 10、30 ms 为 630、410，这里是 647、425；8×5090 在 30 ms 为 950，这里是 936；同一房间这里更高（833 对 690，1988 对 1350）。但它们不含提示和设备修正。

### 17.2 符号与仿真器参数

| 符号 | 含义 | 仿真器 |
|---|---|---|
| $S$ | 机器数 | 流水线的 stage 数 |
| $b,\ g,\ N=bg$ | 一组的请求数、组数、请求总数 | `batch`、`microbatches` |
| $C_s(b)$，$C_{\max}$ | 第 $s$ 台处理一组一步的时间，及其最大值 | 合并算子的时长 |
| $d,\ \sigma$ | 单向时延、每跳软件时间 | 链路时延之和 |
| $B,\ a$ | 上行带宽；每 token 跨一条链路的字节数，8192 | 链路带宽、`hidden` × 2 |
| $N_{\max}$ | 内存放得下的请求数 | 内存池容量、KV 预留 |
| $u,\ X$ | 每用户速度、总速度 | 1/`tpot_s`、`tokens_per_s` |

### 17.3 边界（只算生成）

一组请求单独走一圈需要 $T_0(b)=\sum_s C_s(b)+S(d+\sigma)+(S-1)\,ba/B$。各组大小相同时，一圈的时间是

$$T=\max\big(T_0(b),\ g\,C_{\max}(b),\ g\,b\,a/B\big),\qquad u=1/T,\quad X=gb/T .$$

$T$ 不可能更小，**已证明**（逐项都是下界）。等号成立是**数值验证**：4 组机器 × 4 种时延共 64 个设置，24 个 token 的回放与公式最多差 3.5%，64 个 token 时最多差 1.3%，差别来自有限的测量窗口。例外是上行带宽成为瓶颈时，稳态来得很慢：20 Mbit/s、104 个请求时，24 个 token 给出 275 token/s，1000 个 token 才到 295，公式是 305。

在所有 $bg\le N_{\max}$ 上取没有被其他设置同时超过的点，就是边界。图上有四条界线：

| 区域 | 界线 | 谁在限制 |
|---|---|---|
| 右侧竖线 | $u\le 1/T_0(1)$ | 时延和台数 |
| 过原点的斜线 | $X\le N_{\max}\,u$ | 上下文占用的内存 |
| 顶部横线 | $X\le B/a$，与台数无关 | 上行带宽 |
| 中间曲线 | $X\le b/C_{\max}(b)$，其中 $T_0(b)\le 1/u$ | 机器：读专家，或算力 |

- **填满流水线所需的请求数**：$N^*(b)=b\,T_0(b)/C_{\max}(b)$。$b=1$、30 ms 时，4090 组要 117 个，5090 组 186 个，Strix Halo 组 12 个，Mac mini 组 15 个。机器越快，需要的请求越多。
- **什么时候没有取舍（已证明是充分条件）**：$N_{\max}\max\big(C_{\max}(1),\,a/B\big)\le T_0(1)$ 时，「放满内存、各请求单独一组」在两个指标上都最好。100 Mbit/s 时，4090 组是时延 39 ms 以上，5090 组 57 ms 以上。（更正，审查者指出：原来漏了上行的条件。20 Mbit/s、100 ms 时，5090 组放满 312 个请求与放 272 个总速度相同，每用户却从 1.12 降到 0.98 token/s。）内存大而较慢的两组在这里研究的时延内总有取舍。
- **读专家还是算力**：在内存放得下的范围内，生成阶段始终是读权重更慢（两种统一内存机器要一组超过约 400 个请求才反过来）。算力只在处理提示时成为限制。

### 17.4 哪些指标冲突

- **总速度与每 token 用电基本不冲突。** 每台都按满载功率计时，每 token 用电就是 $S P/X$，与总速度严格反向（已证明）。按忙时计时，它等于 $S P_{\text{空闲}}/X+\sum_s(P_{\text{忙}}-P_{\text{空闲}})\,C_s(b)/b$：第一项随 $X$ 下降，第二项中 $C_s(b)/b$ 随 $b$ 不增，所以只要 $b$ 不减小，两者就一起变好（已证明）。边界上相邻两点偶尔是「$b$ 变小、组数变多」，这时用电会局部上升，空闲功率为满载的 10% 时最多升约 12%。
- **每用户速度与总速度只在机器或上行成为瓶颈时冲突。** 最忙的机器和上行链路都有空闲时，多放请求不会让任何人变慢。机器成为瓶颈后，加大每组可以用每用户速度换总速度；上行成为瓶颈后，再放请求只会让每个人变慢，总速度不变。
- **首 token 时间与总速度冲突。** 一起到达的提示要排队，最后一个的等待时间约与请求数成正比。全部请求同时到达、1000 入 500 出、30 ms、上行一次传一份时，各种首 token 上限下的最高总速度如下（近似，修正值，token/s；括号内为请求数和生成时每用户速度；`--first-token` 给出全部时延）。最后一列是每台始终按满载功率计时，电费等于最便宜 API 价格所需的总速度：

| 末个首 token 不超过 | 10 s | 30 s | 60 s | 300 s | 电费持平 |
|---|---|---|---|---|---|
| 8×4090 | 20（7，3.0） | 98（38，3.0） | 181（80，3.0） | 246（144，2.7） | 369 |
| 8×5090 | 21（7，3.1） | 101（38，3.1） | 185（80，3.1） | 371（318，2.6） | 480 |
| 4×Strix Halo | 无 | 3（1，3.8） | 16（6，3.8） | 30（36，1.6） | 55 |
| 4×M5 Pro | 16（4，4.4） | 53（18，3.5） | 63（36，2.2） | 97（150，1.0） | 33 |

  两组 RTX 在 60 s 以内几乎相同，因为限制都是上行：请求数每多一个，就要多等 0.66 s。6 个点用回放核对：一次传一份时，总速度和首 token 与公式一致；算上其他请求的提示造成的停顿，最慢用户比表中低 3% – 28%（4×M5 Pro、18 个请求是 3.2 而不是 3.5）。上行被平分时，Mac mini 几乎不变，4090 的 80 个请求从 181 降到 117 token/s，首 token 从 58 s 变成 179 s。这是同时到达的情形；请求分散到达时等待更短，没有计算。

  即使没有别人，1000 个 token 的提示在 30 ms 时也要 5.1 s（8 台，修正值 5.7 s），其中 4.6 s 只是在各条上行链路上逐段传输。把提示分段传输可以大幅缩短它；仿真器不分段。

### 17.5 边界怎样移动

- **时延**：总速度下降的比例取决于内存能多放多少请求（17.1 第 1 条）。
- **机器数**：时延和内存成为限制时，$X=(Sm-W)/(\kappa\,(C+Sh))$，$m$ 为单台可用内存，$W$ 为模型大小，$\kappa$ 为一个请求的 KV，$C=\sum_s C_s(1)$，$h=d+\sigma+a/B$。总速度随 $S$ 一直增加，但趋近上限 $m/(\kappa h)$；**平均每台的速度在 $S^*=\frac{W}{m}\Big(1+\sqrt{1+\frac{mC}{Wh}}\Big)$ 时最高**（近似，$b=1$、各台相同）。30 ms 时 4090 约 11 – 12 台，5090 约 9 台，M5 Pro 按整层分配时 5 – 9 台几乎相同，Strix Halo 约 5 台。再多的机器应另组一条流水线，而不是接长这一条：每用户的速度约与 $1/S$ 成正比。
- **上下文长度**：$N_{\max}$ 与长度成反比。4090 组在 30 ms 时，512、2048、8192 个 token 的总速度是 1100、425、109 token/s。
- **上行带宽**：只算生成时，100 Mbit/s 以上几乎没有影响（425 对 1 Gbit/s 的 435）；20 Mbit/s 时上限是 305。算上提示，它常常是第一个限制。

### 17.6 加上提示

请求持续到来时，输出速度**已证明**不超过三个界中的最小者：$gbm/R_0$（$R_0$ 为一组单独完成的时间）、$bm/\max_s(P_s+mC_s)$、$(B/a)\,m/(p+m-1)$。$p,m$ 为输入、输出 token 数，$P_s$ 为第 $s$ 台处理提示的时间。函数 `with_prompts`。

全部请求同时到达、先处理提示再生成时，$X\approx Nm/(T_{\text{末}}+mT)$（近似，函数 `job`；12 个设置与回放相差 2% 以内）。$T_{\text{末}}$ 为最后一个首 token 的时间。条件是**每条上行链路一次只传一份提示**。仿真器让同时的传输平分带宽，那样所有提示几乎同时传完，后面的机器一直在等：4090 组、30 ms、1792 入 256 出时，总速度从 129 降到 43 token/s，最后一个首 token 从 137 s 变成 581 s。这是一条可以直接用在真实系统里的建议。

1000 入、500 出，满载功率为 500、650、150、90 W，空闲功率为 70、80、12.5、6 W（`experiments/hardware_sources.json` 的假设值），电价 0.194 美元/kWh，最便宜的 API 价格（DeepInfra flex 档）折合每百万输出 token 0.584 美元，标准档 0.73 美元；下表对 flex 档，乘以 0.8 就是对标准档。负载放满内存、30 ms 时，电费除以 API 价格有两种算法：

| 30 ms | 输出 token/s，低 – 高 | 始终按满载功率 | 只在计算时按满载功率 |
|---|---|---|---|
| 8×4090 | 246 – 413 | 1.50 – 0.89 | 1.04 – 0.73 |
| 8×5090 | 371 – 509 | 1.29 – 0.94 | 0.74 – 0.51 |
| 4×Strix Halo | 54 – 316 | 1.03 – 0.18 | 0.85 – 0.23 |
| 4×M5 Pro | 125 – 236 | 0.27 – 0.14 | 0.20 – 0.13 |
| 4×M5 Pro，9×2 | 53 – 67 | 0.63 – 0.50 | 0.57 – 0.38 |

前四行前两列的「低」为修正值加上 `job` 的先后次序，「高」为仿真设备速度下的已证明上界；它对应的费用因此是下限，不一定达得到：按 `job`，4090 和 5090 组最低是 1.37 和 1.16，而不是 0.89 和 0.94。最后一列和最后一行是整次运行的回放（`--cost`，上行依次传输），分别用修正值和仿真设备速度。Strix Halo 的范围很宽，因为公开的提示速度（Vulkan）比预测慢 6.9 倍。硬件费用没有计入。放满内存时每用户 0.3 – 2.7 token/s，首 token 要等几分钟以上，那是批量任务，不是对话。

**哪一种功率算法更接近实际**：实验用的是第二种。一张 4090 的公开测量支持它：利用率 33%、51%、80%、99% 时，显卡平均功率是 129、183、263、358 W（vLLM，来源见 17.8），大致与忙时成正比。但那是一张卡、gpt-oss-20b，其他机器没有这样的数据；第一种算法可作为上限。两种算法对 30 ms 以上的 RTX 组差别最大，因为它们大部分时间在等。它们对每组请求数的偏好也不同：始终按满载计时，总速度最高的负载最省；只在计算时按满载计时，组数少而每组大的负载更省（4090 组修正值下，48×3 是 0.608 美元，12×12 是 0.509，6×24 是 0.476），因为一次读入的专家由更多请求分担，代价是每用户更慢。全部负载的搜索见 `--cheapest`。

**把「只算生成的运行」与「一遍提示的计算用电」相加，会低估 RTX 组**：它漏掉了传输提示时全组的等待。30 ms 时，与整次运行相比，Mac mini 和 Strix Halo 组最多低 3%，RTX 组依次传输时低 4% – 16%，平分上行时低 12% – 46%。所以这两组的费用应取自含提示的整次运行。

### 17.7 推测解码（只有计算，没有仿真）

公开的 Qwen3-235B EAGLE-3 测量（8 个请求一批、每步 3 个草稿 token）：每步保留 2.3（对话）到 3.2（代码、数学）个 token，<https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan>。这里假设一步检查 4 个 token，草稿模型本身不花时间，所以是乐观的。

| 最高总速度处的每用户 / 总速度 | 不用 | 用，2.3 – 3.2 |
|---|---|---|
| 8×4090，30 ms | 3.0 / 425 | 4.4 – 6.1 / 615 – 856 |
| 8×4090，100 ms | 1.1 / 161 | 2.5 – 3.5 / 354 – 493 |
| 8×5090，30 ms | 3.0 / 936 | 5.5 – 7.7 / 877 – 1221（受上行限制） |
| 4×Strix Halo，30 ms | 0.7 / 564 | 0.8 – 1.1 / 627 – 872 |
| 4×M5 Pro，30 ms | 1.3 / 301 | 2.3 – 3.3 / 540 – 751 |

它在时延成为限制时最有用：4090 组在 100 ms 时两个指标都提高约 2.2 – 3.1 倍；上行带宽成为限制时，情况不同：一次要传 4 个 token，只保留 2.3 – 3.2 个，所以总速度的上限从 1526 降到 877 – 1221 token/s。原来就受上行限制时，总速度一定下降；原来受别的限制时，要看保留多少：5090 组在 30 ms 从 936 变成 877（保留 2.3 个，略降）或 1221（保留 3.2 个，上升）。没有计算的代价：这类草稿模型要用几个中间层的隐状态，它们在不同的机器上，需要额外传输。

### 17.8 与公开的批处理测量核对（没有用来拟合）

| 测量 | 实测 ÷ 预测的每步时间 |
|---|---|
| RTX 4090，vLLM，gpt-oss-20b，1 – 16 个请求，上下文约 350 和 1200 | 0.97 – 1.34 |
| 同上，上下文约 4300 | 1.14 – 1.33 |
| 同上，上下文约 8400 – 16600 | 1.22 – 2.74 |
| DGX Spark，llama.cpp，三个 MoE 模型，1 – 4 个请求 | 0.92 – 1.15 |
| 同上，8 – 32 个请求 | 0.49 – 0.90 |

所以批处理公式在本节用的批大小和 2048 的上下文上有依据，并且在修正系数 1.5 以内。两处没有依据：上下文 8000 以上（实际更慢）；Strix Halo 和 Mac mini 上的 MoE 批处理，没有找到公开测量。软件也很重要：同一张 4090 用 llama.cpp 处理 16 个请求，每步要 43.5 ms，vLLM 是 13.5 ms。「64 个请求 1065 token/s」那一条实际同时只运行 16 个，其余在排队。来源：<https://github.com/chenboju/llm-serving-benchmark>，<https://github.com/ggml-org/llama.cpp/blob/master/benches/dgx-spark/dgx-spark.md>。

### 17.9 可检验的预测，以及什么结果会推翻它

锁定表里的每个点从已存好的上下文开始，只生成 24 个 token，这样测到的是生成阶段。若改用完整的提示，8×4090 在 100 Mbit/s 下就测不到：最后一份提示传完时，第一批请求早已结束，没有「全部请求都在生成」的时段。

| 量 | 预测 | 推翻它的结果 |
|---|---|---|
| 锁定表的每用户速度和总速度 | 相差 2% 以内 | 超过 5% |
| 同一时延下 4090 组的边界 | 0.2 ms 有明显取舍；100 ms 只有一个最优点 | 100 ms 时有另一个设置的总速度更高 |
| 一组请求加倍、组数减半 | 在最高总速度处，两个指标都变差或不变 | 总速度更高 |
| 单请求组数超过 $N^*(1)$ | 总速度不变，每用户速度按比例下降 | 总速度继续上升 |
| 标为 does not fit 的 4 个点 | 因内存失败 | 成功运行 |
| 有提示的 4 个点 | 最后一个首 token 的时间相差 2% 以内 | 超过 5%：先查同时传输怎样分带宽 |

**含提示的运行**另锁定在 `many_users_prompt_predictions.txt`（2026-12-20 写下，晚于第一张表，早于任何含提示的运行；`--mixed` 重新生成）。19 个设置，每个给出两种设备速度和两种上行方式：依次传输（新的仿真选项）和平分。可检验的规律：4090、5090 组在 30 ms 时，依次传输的总速度是平分的 1.3 – 2.8 倍；Mac mini 和 Strix Halo 组的差别不超过 1.1%。

**没有仿真、只有计算的 RTX 行**：4090、5090 组在 30 ms、带提示、500 个输出 token 的运行太长，页面显示的是回放值，见 `many_users_rtx_calculated.txt`（`--long`），前两列指标与 `many_users_prompt_predictions.txt` 相同。同一文件里的 25 和 50 个输出 token 的行用来与仿真核对，写下时没有这些运行。短运行有 86% – 96% 的时间在处理提示，所以主要检验提示阶段；其后的生成阶段由第一张锁定表里 30 ms 的行检验。

**哪个输入会推翻电费结论（30 ms，1000 入 500 出，每次只改一个输入，以修正值为起点，始终按满载功率计）**：

| 组与负载 | 功率或电价升高，或 API 价格降低 | 生成再慢 | 提示再慢 |
|---|---|---|---|
| 4×M5 Pro，9×2（首 token 30 s） | 1.6 倍（每台 143 W；只在计算时按满载计是 158 W；Apple 的最大值是 145 W） | 1.7 倍 | 4.9 倍 |
| 4×M5 Pro，不限首 token | 3.8 倍 | 8.0 倍 | 8.6 倍 |

Strix Halo 在起点上就不确定：不限首 token 时是 1.03（只在计算时按满载计是 0.85）；首 token 不超过 300 s 时不达标（30 对 55 token/s），提示要比公开的 Vulkan 结果快约 3 倍才会达标。

**隐状态改为 8 位（30 ms，只有计算，不限首 token，始终按满载功率计）**：电费与最便宜 API 价格之比，5090 组从 1.29 降到 0.94（仿真设备速度下 1.16 降到 0.82），4090 组从 1.50 降到 1.22（1.37 降到 1.10）。这里放得下的请求数不变，因为 KV 仍是 16 位。对回答质量的影响不在模型内。

### 17.10 与正式结果对比（两张锁定表都没有改）

| 预测 | 结果 |
|---|---|
| 锁定表的每用户速度，相差 2% 以内 | **符合，1 个例外**。264 个可比的数中 263 个相差不超过 0.7%。例外是 8×5090、10 ms、17 组×18 个、仿真设备速度：低 2.3%。原因是仿真只生成 8 个 token，锁定表是 24 个；同样只生成 8 个时，回放是 3.247，仿真是 3.246 token/s |
| 4 个放不下的设置会失败 | **符合**，两种设备速度下都失败 |
| 含提示的运行，最后一个首 token 相差 2% 以内 | **28 次中 27 次符合**。Mac mini 和 Strix Halo 组（22 次）不超过 0.3%，RTX 组在 30 ms 时不超过 0.03%。8×4090 同一房间、11×13 是 17.64 s，锁定值 17.28 s（+2.1%），原因见下 |
| 含提示的运行，总速度 | 全部在 0.42% 以内 |
| 只有计算的 RTX 行，用短运行核对 | 全部在 0.06% 以内 |

**同一房间的 RTX 组为什么首 token 更晚**：锁定时的回放没有算显卡与主存之间的 PCIe 拷贝。补上以后（`burst(bus=…)`，`--bus`），8×4090 得到 17.645 s，仿真是 17.645 s；慢设备得到 30.18 s，仿真是 30.17 s；8×5090 是 36.52 和 63.39 s，仿真是 36.52 和 63.38 s。0.36 s 分成两部分：提示自己的拷贝时间占 0.06 s；其余 0.30 s 是因为已有首 token 的请求只传很小的隐状态，拷贝几乎不花时间，于是在长提示拷贝的 4.4 ms 里排到它前面，每超过一次就让提示多等一步生成（约 14 ms）。在锁定的回放里，它们始终排在提示后面。Mac mini 和 Strix Halo 没有独立显存，不受影响。30 ms 的两种设备速度下误差都很小。**这是看到结果之后的解释，不是盲测。**

**对 30 s 期限的影响**：慢设备下 11×13 是 30.17 s，刚好超过期限。这说明这一个负载踩在线上，不说明这组机器做不到。略小的 11×12 预测是 16.30 s 和 27.88 s（仿真设备速度和修正值，已含 PCIe），总速度 660.5 和 479.8 token/s，最慢用户 5.48 和 4.11 token/s。写下时没有这个设置的仿真。

### 17.11 没有做的

没有计算网络波动或机器离线；链越长越脆弱，这里的长流水线会受影响（第 6、13 节）。没有连续批处理：各组大小固定。没有仿真隐状态的降位（计算见 17.9）。请求的专家选择假设为均匀独立，真实的一批不同主题的请求可能多读一些，界限见 16.5。没有计算硬件费用。没有计算 gpt-oss-120b。

**界面说明（英文）**：*Many people can share one large model that is split over computers in different places. While one computer works on one request, the others work on other requests, so the delay between places mostly limits how fast each user gets an answer and not how much the group produces. This only works while the computers have memory for enough conversations. Groups of fast graphics cards run out of memory first, and far apart they stand idle much of the time. Small computers with a lot of memory keep most of their total speed, but each user then gets only about one token per second if the memory is full, and about three if fewer people share the group.*

**界面说明，取舍（英文）**：*Each point is one way to run the same computers. Serving more people at once does not slow anyone down until the computers or their upload links are busy all the time; from then on, a higher total speed means a slower answer for each user. Total speed and electricity per token hardly conflict: with every computer at full power, more tokens per second always means less electricity for each. A longer line of computers holds more conversations but makes every user wait for more hops, so beyond a certain number it is better to start a second group.*

**界面说明，与数据中心比较（英文）**：*Costing less than the price of a data-center service and being as efficient as a data center are different claims. By these calculations, four small computers with low power use need less money for electricity than the cheapest published price for the same model, a service class in which requests may wait up to ten minutes. They still use more electricity per token than a busy data center, which can run thousands of requests together. Desktops with large graphics cards are below the price in one room; at 30 ms the result depends mainly on how much power they draw while they wait, and at 100 ms they lose about four fifths of their speed. The power figures are partly assumed and the cost of the computers is not included.*

## 18. 核对模型参数与三项假设（2026-12-20，不是预测）

**结论**：各模型的尺寸没有发现错误。70B 和 8B 的重量按 4.5 位、不含输出层计算，比常用的 Q4_K_M 文件少读 8% 和 15%；DeepSeek 的 KV 多算三分之一，这在代码里已注明。对结论影响最大的模型假设是**机器之间的隐状态按 16 位传输**：llama.cpp 默认按 32 位计算，传输量会加倍。

**已核实**（`audit_models.py`，只用公开的 config.json 和 GGUF 文件头，不用我们的公式）：层数、宽度、头数、KV 头数、头宽、前馈与专家宽度、专家数、每 token 专家数、稠密层数、词表都与公开值相同。405B 只核对了 config 和文件大小。单请求、上下文 257 时，仿真值与由文件算出的值之比：

| 模型 | 文件大小 | 每 token 读取 | 每 token 运算 | KV | 隐状态 |
|---|---|---|---|---|---|
| gpt-oss-120b | −0.1% | −1.4% | −0.3% | 相同 | 相同 |
| gpt-oss-20b | −0.1% | −0.3% | −0.1% | 相同 | 相同 |
| Qwen3-235B-A22B | −0.1% | −1.3% | −0.2% | 相同 | 相同 |
| DeepSeek-R1 | −0.2% | −2.7% | −1.9% | +33% | 相同 |
| 70B（4.5 位），对 Q4_K_M | −9.4% | −8.1% | −1.5% | 相同 | 相同 |
| 70B（4.82 位），对 Q4_K_M | −3.0% | −1.6% | −1.5% | 相同 | 相同 |
| 8B（4.5 位），对 Q4_K_M | −20% | −15% | −6.9% | 相同 | 相同 |

4.5 位本身是 Q4_0 格式的正确值，校准设备时用的也是 Q4_0，而且同样没有计输出层。

**三项假设（近似，`audit_assumptions.py` 的回放，不是仿真）**：

| 结果 | 现值 | 隐状态 32 位 | KV 8 位 | 专家从不重合 – 热门程度 1/名次 |
|---|---|---|---|---|
| R5，4×Mac mini，30 ms，36 个请求：总速度 | 94（慢设备 63） | 72（58） | 95（63） | 89 – 105（59 – 74） |
| 同上，最后一个首 token | 40 s（60） | 100 s（85）；依次传输时 68 s（75） | 不变 | 不变 |
| 同上，电费，美元/百万 | 0.19 – 0.31 | 0.19 – 0.34 | 0.18 – 0.31 | 0.16 – 0.33 |
| R5，8×4090 同一房间，最慢用户 | 5.3（3.9） | 4.7（3.7） | 没有算 | 没有算 |
| R4，2×Strix Halo，30 ms | 0.148 s | 0.149 s | 0.148 s | 单请求，不受影响 |
| R1，一台 M5 Pro，70B | 0.138 s | 不传输 | 0.138 s | 不是 MoE |
| R2，2×4090，最多 64 个请求，256 个输出：总速度 | 259 | 154 | 没有算 | 不是 MoE |
| R2，同上，65 个输出 | 119 | 67 | 没有算 | 不是 MoE |

隐状态用 32 位时，R2 的共享优势要乘以约 0.6：256 个输出 token 从 1.9 – 3.5 倍降到约 1.1 – 2.1 倍，65 个从 1.5 – 2.0 倍降到约 0.8 – 1.1 倍，即不再有优势。原因是 30 s 的首 token 限制由上行决定，能同时服务的请求从 64 个降到 40 个。真实软件可以先转成 16 位再传，那样现值仍成立。

R1 若用 Q4_K_M 并计入输出层，一台 M5 Pro 是 0.150 s，慢 9%；R2 的共享总速度不变（65 个输出）或降 20%（256 个，因为只放得下 44 个请求）。单台台式机也会变慢，倍数没有重算。

**其他程序在机器之间传多少位**（2026-12-20 读代码或文档，没有运行任何程序）：

| 程序 | 每个隐状态元素 | 依据 |
|---|---|---|
| llama.cpp（RPC） | 32 位 | 代码：矩阵乘法结果的默认类型是 F32（[ggml.c 第 1685 行](https://github.com/ggml-org/llama.cpp/blob/336d4593b161582f2783fda26c5c381f1ec10533/ggml/src/ggml.c#L1685)、[第 3467 行](https://github.com/ggml-org/llama.cpp/blob/336d4593b161582f2783fda26c5c381f1ec10533/ggml/src/ggml.c#L3467)），跨机器时按张量原样复制（[ggml-backend.cpp 第 848 行](https://github.com/ggml-org/llama.cpp/blob/336d4593b161582f2783fda26c5c381f1ec10533/ggml/src/ggml-backend.cpp#L848)）。两台服务器之间的复制先回到主机再发出（[ggml-rpc.cpp 第 1112 行](https://github.com/ggml-org/llama.cpp/blob/336d4593b161582f2783fda26c5c381f1ec10533/ggml/src/ggml-rpc/ggml-rpc.cpp#L1112)） |
| prima.cpp | 32 位 | 代码：[llama.cpp 第 17819 行](https://github.com/strandline/prima.cpp/blob/2cc01483fd24e67ec67a1c9590c068c109922c0e/src/llama.cpp#L17819)，读的是 2025 年 5 月的一个复刻，GitHub 对原仓库返回 404 |
| exo（MLX） | 模型的类型，这里的模型一般是 16 位 | 代码：层的输出不经转换直接发送（[pipeline.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/sharding/pipeline.py#L140)）；16 位是由 mlx-lm 按 `torch_dtype` 转换模型推断的 |
| Petals | 默认 16 位，可选压缩 | 代码：[server.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/server.py#L520)，`--compression` 默认为 `NONE`。[论文](https://arxiv.org/abs/2209.01188)说压缩使带宽减半，质量没有明显下降 |
| vLLM（流水线并行） | 两个 16 位张量，合计 32 位 | 代码：隐状态和残差分开发送（[llama.py](https://github.com/vllm-project/vllm/blob/25da154960f91415b50fd77d14781f4e7be7aa6e/vllm/model_executor/models/llama.py#L443)），Qwen3 MoE 和 gpt-oss 相同 |
| distributed-llama | 约 8 位（Q80，8.5 位），用于 4 位模型 | 代码和文档：[README](https://github.com/b4rtaz/distributed-llama/blob/88e1cf3435a97c66472089afb5a2ba88f8144ea9/README.md)。它在每层内切分，不是流水线，传输次数不同 |

所以 16 位有真实程序在用，但 llama.cpp、prima.cpp 和 vLLM 的字节数是我们假设的两倍。llama.cpp 还要经主机中转，仿真假设机器直接相连。

## 19. 同一个家里的机器：链路决定什么（R6，盲测）

脚本 `home_links.py`（分析；`--published` 与公开结果核对；`--pilot` 锁定表；`--map` 边界地图；`--full` 完整预测；`--check` 自检）。锁定的预测在 `home_links_pilot_predictions.txt`（试点）和 `home_links_full_predictions.txt`（全部设置）。第一版试点表在任何 R6 正式运行之前写下；链路目录更正后，两张表在试点开始前重新写成现在的样子（改了什么见 19.5）。链路参数读自 `experiments/link_sources.json`。模型是 Qwen3-235B-A22B（4 位，132 GiB）。

### 19.1 结论

1. **按层切分时，家里任何一种有线链路都够用，换更快的线几乎没有好处。** 4×Mac mini M5 Pro、一个请求：1 Gbit/s 以太网 19.3 token/s，10 Gbit/s 19.3，Thunderbolt 5 直接内存访问 19.6（设备慢 1.5 倍时约 13）。速率超过约 80 Mbit/s 后，再快也不到 5%。程序的影响更大：llama.cpp 每次多出的 3 ms 使它降到 15.7 – 15.8。
2. **每层都切分（张量切分）要快一倍以上，但只在消息时延足够低时成立。** 4 台 Mac、一个请求时，单条消息的时延要低于约 29 µs（环形求和）或 174 µs（各机器互相直发）。Thunderbolt 5 直接内存访问是 21 µs，预测 42.6 token/s。经 TCP 的以太网是 211 µs，现有程序用环形求和，预测只有 3.9，比按层切分慢 5 倍。
3. **决定生成速度的是时延，不是速率。** 4 台机器用环形求和时，每个 token 有 1128 轮消息，每轮只有 2 KB。速率决定的是处理提示和很多请求同时用的情况。
4. **36 人同时用时，机器的计算成为限制。** 4 台 Mac 按层切分最多约 4.2 token/s（慢设备 2.8），与链路无关，达不到 5；Thunderbolt 5 直接内存访问加张量切分是 6.8（4.7），是否达到 5 取决于设备实际速度。达到 1 token/s 很容易。
5. **每家各放一整个模型、家与家之间只转发整个请求时，互联网时延几乎不再有影响**（一次回答 12.7 s 里占 0.06 s）。代价是每家都要有放得下模型的内存（19.6）。

### 19.2 每种链路的参数

| 符号 | 含义 | 仿真器 |
|---|---|---|
| $\delta$ | 一条小消息从一台到另一台的单向时延，含网络栈和程序 | 通道的 `latency_s` |
| $\sigma$ | llama.cpp 每条消息另加的时间：Mac 3 ms（2 – 4.6），其他 7 ms | 加在 `latency_s` 上 |
| $r$ | 有效载荷速率：交换机上是一台机器的，直连线是一根线每个方向的，无线是所有机器共用的 | `rate_send_Bps` |
| $p$，$L$，$a$ | 机器数、层数、一步的隐状态字节数（每个序列的每个 token 8192） | tp 或 stage 数、`layers`、`hidden` × 2 × 批 |
| $A$，$D$ | 一台机器做整个模型的一步时，每台都要重复的时间和可以平分的时间 | 每层 9 次算子启动、输出层、归一化；其余 |

经 TCP 时 $\delta$ = 目录里的线路时延 + 61 µs。这 61 µs 使以太网正好等于 MLX 实测的 210.9 µs；**假设**其他 TCP 链路相同。Thunderbolt 5 直接内存访问用实测的 21.3 µs，已含程序。MLX 只有 Mac 版；在 Strix Halo 和 RTX 上，这里**假设**有一个同样快的程序：经 TCP 也加 61 µs，USB4 直接内存访问共 22.4 µs，100 Gbit/s 网卡共 21.3 µs（后两者的裸消息是 6.3 和 5.2 µs，程序部分 16 µs 是假设）。llama.cpp 的 $\sigma$ 加在线路时延上，不再另加 61 µs；它在这些机器上没有直接内存访问。原文没有说明 21.3 和 210.9 µs 是单向还是往返；若是往返，张量切分在两种链路上都会更快；锁定表的上端按一半计算 21.3 µs。

### 19.3 公式

按层切分，一个请求：$T=A+D+p(\delta+\sigma)+(p-1)\,a/r$。多个请求按 17.3 节。

张量切分：$T=A+D/p+2L\,E$，$E$ 是一次求和的时间：

| 求和方式 | 轮数 | 交换机 | 每对一根线 | 无线 |
|---|---|---|---|---|
| 环形 | $2(p-1)$ | $2(p-1)\big(\delta+\frac{a}{pr}\big)$ | 相同 | $2(p-1)\big(\delta+\frac{a}{r}\big)$ |
| 直发，$p=2$ 或 $a<64$ KiB | 1 | $\delta+(p-1)\frac{a}{r}$ | $\delta+\frac{a}{r}$ | $\delta+p(p-1)\frac{a}{r}$ |
| 直发，其他 | 2 | $2\big(\delta+(p-1)\frac{a}{pr}\big)$ | $2\big(\delta+\frac{a}{pr}\big)$ | $2\big(\delta+(p-1)\frac{a}{r}\big)$ |

**更正（第一阶段运行之后）**：表中无线的环形一格过慢，因为它假设所有机器做完一轮才开始下一轮。环形里每台机器只等自己的邻居，先收到的立刻开始下一轮，时延被别人的发送时间盖住。更好的式子是 $2(p-1)\max\big(\frac{a}{r},\ \delta+\frac{a}{pr}\big)$（**近似**，与逐条消息的重放相差 −0.2% – 1.7%）。即使几台机器平分空中时间，只要时延有 5% 的随机波动，同步也会自己散开，结果接近这个式子（4×Mac mini 的首 token：平分 13.3 s，排队 12.6 s，锁定表 16.8 s；脚本 `exchange_replay.py`）。

其余公式**已证明**，前提是各机器同时开始、每个方向一次只发一条消息（fifo），并且求和本身不占算子启动时间。两个方向共用速率时，交换机上的传输项加倍；每对一根线时，只有直发或 $p=2$ 才加倍。设备时间与仿真器的计费函数 `_layer_costs` 逐项比较，24 个设置最多差 0.01%；要对上，每个算子的启动时间须设为 $9L/(2L+1)$ 倍的 `launch_s`。sim-engineer 用仿真独立得到的 M3 Ultra 数值（2、4 台，0、10、50 µs，50 Gbit/s）与公式最多差 0.01%。

**分界时延**（已证明，忽略传输项）：张量切分更快，当且仅当 $\delta<\dfrac{(1-1/p)\,D}{2LR-p}$，$R$ 是求和的轮数。机器越快，$D$ 越小，要求越严：

| 机器组 | 直发 | 环形 |
|---|---|---|
| 4×Mac mini M5 Pro | 174 µs | 29 µs |
| 2×Strix Halo | 156 µs | 77 µs |
| 4×Strix Halo | 236 µs | 39 µs |
| 8×RTX 4090 | 76 µs | 5 µs |
| 8×RTX 5090 | 44 µs | 3 µs |

8 台时 Qwen3 只有 4 个 KV 头，**假设**多出的机器各存一份副本。$p=3$ 不能整除，没有给张量切分的数。

### 19.4 与公开结果核对（没有拟合）

| 来源 | 1 台 | 2 台 | 4 台 |
|---|---|---|---|
| Qwen3-235B，8 位，M3 Ultra，exo，Thunderbolt 5 直接内存访问：预测 / 公开，每 token ms | 50.4 / 51.3 | 38.0 / 38.2 | 29.5 / 31.3 |

- 常数的来源：设备参数来自 Llama 2 7B 跑分（第 15 节），时延来自 JACCL 论文。exo 的速度没有用来定任何常数，但计算前我已经看过。
- **只看速度分不开链路时延和重复的工作。** 如果什么都不重复，每次求和要 67 µs（2 台）和 99 µs（4 台）；如果 9 次启动全部重复，是 25 和 35 µs。直接测得的 21.3 µs 支持后者。4 台比 2 台多出的约 10 µs 没有解释。
- **留出的检验：两台 Mac mini M4 Pro，Qwen3.5-35B-A3B。** 预测加速 1.17 – 1.21 倍，公开的是 1.28 – 1.37 倍，**预测偏低**。原因可以定位：若只有 0.38（exo）到 0.97（MLX）倍的启动时间被重复，就与公开值一致；MLX 的差别还来自它可平分的部分比计费慢。因此锁定表给出 0.4、1、1.2 倍三种情况。1.2 倍来自 4 台 M3 Ultra。仿真器独立给出同样的偏低值（sim-engineer），所以差距来自共同的常数或假设。0.4 倍加上一半的时延（10.65 µs）给出 1.43 – 1.46 倍，高于公开值，因此锁定表的上端覆盖了它；页面应说明 Thunderbolt 5 的张量切分很可能显示得偏慢。
- llama.cpp 按层切分的损失，M3 Ultra 是每条消息 1.9 – 4.6 ms，两台 M4 Pro 是 2.7 – 3.2 ms，与 3 ms 一致。它包含等待显卡和拷贝，不能再细分。
- DeepSeek 用 exo 的结果没有用：图上没有说明单机时的位数。

### 19.5 可检验的预测，以及什么结果会推翻它

试点（4×Mac mini M5 Pro，一个请求，256 个提示 token，再生成 8 个；全部数值见锁定表）：

| 链路 | 按层，MLX | 按层，llama.cpp | 张量切分 |
|---|---|---|---|
| 1 Gbit/s 以太网 | 19.3；首 token 0.66 s | 15.7 | 3.6；首 token 5.5 s |
| 10 Gbit/s 以太网 | 19.3；0.62 s | 15.8 | 3.9；0.93 s |
| Thunderbolt 5 当网络用（TCP） | 19.3；0.61 s | 15.8 | 3.9；0.52 s |
| Thunderbolt 5 直接内存访问 | 19.6；0.61 s | 没有 | 42.6；0.28 s |

与第一版试点表（提交 92d2775）相比：MLX 和张量切分的主要值不变（生成步数从 64 改为 8 只影响第四位）；llama.cpp 高约 0.4%，因为第一版多加了 61 µs；加了 Thunderbolt 5 TCP，去掉了不存在的「llama.cpp + 直接内存访问」。Thunderbolt 5 直接内存访问的张量切分区间从 20 – 49 变为 19 – 54 token/s：下端用 0.35 GB/s（由 4 台实测的 5.6 Gbit/s 求和速率推出），上端用一半的时延。

**试点结果**（`experiments/results/r6-pilot`，从提交 70b17ee 运行）：有预测的 9 个设置，首 token 和每 token 时间都与锁定值相差 0.01% 以内。这说明公式与仿真器算的是同一个模型，**不说明**真实机器会这样快；对真实机器的依据仍只有 19.4。

**第一阶段结果**（`experiments/results/r6-home`；163 个主值与锁定表相比，161 个相差 1% 以内）。两个例外都是一个请求的首 token：

| 设置 | 仿真 / 锁定 | 原因 |
|---|---|---|
| 4×Mac mini，Wi-Fi 7，张量切分 | 12.6 / 16.8 s | 公式错，见 19.3 的更正。独立重放得 12.62 s。更正后的行在 `home_links_corrected_predictions.txt`（`--corrected`）；36 个请求时每人是 0.218 token/s，不是 0.169 |
| 4×Strix Halo，100 Gbit/s 网卡，张量切分 | 0.396 / 0.365 s | 仿真里消息的先后次序不是最好的。12 条消息本可以分 3 批同时走完，但每个端口严格按到达次序发送，排在前面的消息会挡住后面能走的。独立重放得 0.398 s（同时到达的消息按仿真器写明的次序排；次序不同时到 0.409 s）。0.365 s 是次序合适或端口平分带宽时的值 |

第二个例外不改公式：真实网卡会让几条消息同时前进，更接近 0.365 s。它对生成速度只有 0.7%，只影响交换机上的直发。

**最终结果**（两个阶段都从提交 d173ed6 重新运行）。我用锁定表（无线的行用更正值）自己比较了 `study.json` 中 518 个主值和慢设备值，3 个相差超过 2%，都是一个请求、张量切分的首 token：

| 设置 | 仿真 / 预测 | 原因 |
|---|---|---|
| 4×Strix Halo，100 Gbit/s 网卡 | 0.396 / 0.365 s | 消息次序，见上表 |
| 4×Strix Halo，10 Gbit/s，慢设备 | 2.49 / 2.56 s | 算子启动在仿真里放慢 1.5 倍，在公式里放慢 6.9 倍，见下面的定义；差 0.07 s，正好是这一项 |
| 4×Mac mini，Wi-Fi 7，慢设备 | 12.62 / 12.94 s | 更正后的式子是近似：它把机器的计算时间全部加上，实际上大部分被别人的消息盖住。逐条消息重放得 12.62 s |

较大分组（4×9、2×18）的预测在运行前锁定，相差不超过 0.05%。

**电费差约一倍，原因是批的大小，不是等待**（4×Mac mini，36 个请求，每百万输出 token）：按层切分 0.185 美元，张量切分（Thunderbolt 5 直接内存访问）0.095。用 R5 的方法（空闲 6 W，计算时 90 W）独立重算，两个数都相同。差额的 94% 来自计算时间：四台合计 683 s 对 347 s。按层切分分成 9 组，每一步把权重读 9 遍，合计 262 GiB；36 个请求一批只读 115 GiB。若按层切分也只用一批，计算是 329 s，比张量切分还少 18 s，但那样总有三台在等，总速度只有 55 token/s。张量切分的好处是：一批服务所有人，而四台仍同时工作。其余 6% 是运行更久的空闲用电。等待时按空闲功率计是**假设**。

**但 9 组 × 4 个请求对家里的链路不公平。** 这个分法是为 30 ms 选的：组多，才能在消息路上时让每台机器有事做。家里时延短，4 组 × 9 个更好，因为读一遍权重能服务更多请求。锁定的预测在 `home_links_groups_predictions.txt`（`--groups`，在这种分法的任何运行之前写下）：4×Mac mini 用 1 Gbit/s 以太网时，每人 3.50 token/s（不是 2.92），总速度 108（99），电费 0.154 美元（0.185），但最后一个首 token 是 41 s（31）。张量切分仍然更好：总速度是 1.56 倍，电费少 38%，而不是 1.70 倍和 49%。

**慢设备的定义**：1.5 倍（提示 RTX 3.8 倍）乘在整台机器的设备时间上，包括处理器和主存。第 16.4 节里误差最大的正是主存里的专家，实测是仿真的 1.47 – 1.69 倍，所以只放慢显卡会漏掉主要部分。提示用 3.8 倍的依据只有模型全在显卡上的机器；对专家在主存的台式机没有实测，是**假设**。仿真在提示里只把算子启动放慢 1.5 倍（公式里是 1.7 – 6.9 倍），这使慢设备的首 token 最多低 2.7%，两种定义都说得通。

完整预测里值得先看的几点（「假设的程序」指 19.2 的假设）：

- 4×Strix Halo 用 100 Gbit/s 网卡和假设的程序：张量切分 29 token/s，按层切分加 llama.cpp 是 9.8。2×Strix Halo 经 USB4 直接内存访问是 20.4，对 11.4。缺的是程序，不是线。
- 8×RTX 按层切分加 llama.cpp 是 13 – 15 token/s，几乎全部时间在等程序；没有这 7 ms 会是 49 – 77。
- Wi-Fi 上按层切分仍可用：4×Mac mini 经 Wi-Fi 7 是 13.0（llama.cpp）；张量切分是 0.25。

- 仿真应与 token/s 相差 2% 以内，与首 token 相差 3% 以内。超过就说明切分的内容、轮数或启动时间与这里的定义不同，先查定义。
- 在仿真里把 $\delta$ 从 10 µs 提到 1 ms，张量切分的每 token 时间应是一条直线，斜率为直发 188、环形 1128。
- 张量切分的首 token 随 $1/r$ 变化，生成速度几乎不随 $r$ 变化。
- 对真实机器，区间是锁定表的 `low` 到 `high`，不是仿真值。

**张量切分的整次运行可以由两段拼成**：1000 个提示 token 的一遍，加上 499 倍的每 token 时间。锁定表就是这样算的，每 token 时间取上下文 1250。仿真里可以用提示 1246、再生成 8 个 token 得到它。用公式逐步累加 499 步来核对，差别不超过 0.8%（36 个请求时不超过 0.01%）；若直接在提示 1000 之后取 8 个 token，每 token 时间会低 0.1% – 1.9%。

地图（`--map`）覆盖时延 1 µs – 100 ms、速率 10 Mbit/s – 100 Gbit/s，两种切分用同一程序。张量切分在地图里取环形和直发中较快的一种。以太网上现有的程序只用环形，所以 `wrong_colour` 标出颜色与该链路自身预测不符的点：4×Strix Halo 的 10 Gbit/s 以太网，以及 36 人时 4×Mac 的 Thunderbolt 5 TCP。

### 19.6 另一种做法：每家放一整个模型，家与家之间只转发整个请求

（页面只用本节的「一个人的回答时间」。能服务多少人的数，这里多数按一次只答一个计，而且是十家合计；以 19.11 和 R7 的仿真为准，两者不能直接比较。）

脚本 `whole_requests.py`（计算，不是仿真；`--check` 与独立的小模拟核对；`--json` 给页面）。提示 1000 个 token，回答 500 个，上行 100 Mbit/s。每家有 4×Mac mini M5 Pro（Thunderbolt 5 直接内存访问，张量切分），或 2×Strix Halo（USB4，llama.cpp 按层切分）。

**一个人的回答时间**（秒；括号内是慢设备：生成慢 1.5 倍，读提示慢 1.7 倍（Mac）或 6.9 倍（Strix Halo），与 R5、R6 相同。第一版对提示也只用 1.5 倍，已更正；不带括号的数没有变）：

| 单向时延 | 整个请求发给另一家（Mac） | 同样的机器分在四家，模型按层切开 | 整个请求发给另一家（Strix Halo） |
|---|---|---|---|
| 10 ms | 12.7（17.9） | 51（66） | 47.5（85.7） |
| 30 ms | 12.8（18.0） | 91（106） | 47.6（85.8） |
| 100 ms | 12.9（18.1） | 231（246） | 47.7（85.9） |

整个请求只多一次往返；按层切开时每个 token 都要多付 4 次单向时延。表中已经是分在四家时较快的切法：若每层都切开，10 ms 时一次回答要约 1300 s，30 ms 时约 3200 s（每次求和只用一轮的程序，现有的环形更慢）。前提是连接已经建好，回答连续发回，不逐个等待确认。

**等到一家空闲要多久**（Mac，秒，平均 / 100 次里 95 次不超过）。请求随机到达（Poisson），回答长度随机（指数分布，平均 12.7 s），一家一次只答一个，总能找到空闲的那家（M/M/c，**已证明**的公式）：

| 每家忙的时间 | 1 家 | 3 家 | 10 家 | 30 家 |
|---|---|---|---|---|
| 5% | 0.67 / 0 | 0.00 / 0 | 0 / 0 | 0 / 0 |
| 20% | 3.2 / 22 | 0.13 / 0 | 0 / 0 | 0 / 0 |
| 40% | 8.5 / 44 | 1.0 / 7.3 | 0.02 / 0 | 0 / 0 |
| 60% | 19 / 79 | 3.8 / 21 | 0.32 / 2.2 | 0.01 / 0 |

用独立的模拟核对了 3 种情况（各 40 万个请求），均值和 95% 值都相差 2% 以内。回答都一样长时，均值约为表中的一半。时间与回答时间成正比，所以 Strix Halo 的等待是 3.7 倍。

**一家同时答几个请求时，共享的好处还剩多少**（近似：只看同时有几个请求；与逐个 token 的模拟相差 2% 以内）。同时答的人数上限取每人仍有 5 token/s：Mac 96 人，Strix Halo 4 人。10 家合用比自己一家平均快多少秒：

| 每家忙的时间（按一次答一个计） | Mac：一次一个 | Mac：同时答 | Strix Halo：一次一个 | Strix Halo：同时答 |
|---|---|---|---|---|
| 5% | 0.7 | 0.2 | 2.5 | 1.2 |
| 20% | 3.2 | 1.0 | 12 | 5.0 |
| 40% | 8.5 | 2.2 | 32 | 11 |
| 60% | 19 | 3.5 | 70 | 18 |

同时答之后还剩约 20% – 45% 的好处。Mac 在 60% 时，一家自己答平均 16.4 s，十家合用 12.8 s。所以**一家人自己用时，向别家借机器的理由很弱**；共享的价值在于让没有这种机器组的人也能用，以及机器关着或坏掉时有替代。后一点没有计算。

**每家需要什么**：模型 132 GiB，每个请求另加 0.27 GiB。4×Mac mini M5 Pro 约 11,200 美元（含 6 根线），2×Strix Halo 约 6,900 美元。电费按始终满载计，每百万输出 token，对照最便宜的 API 价格 0.584 美元：Mac 一次一个 0.49（慢设备 0.70），36 人 0.12（0.17）；Strix Halo 一次一个 1.54（2.77），36 人 0.41（1.19）。这是上限；19.5 的方法把等待时间按空闲功率计，Mac 36 人是 0.095。即使 36 人始终在用，Mac 组也要 4 年（慢设备 7 年）才省回买机器的钱，超过假设的 3 年寿命。所以经济上成立的前提是机器本来就有。

**这怎样改变「单台机器放不下模型」这个前提**：前提仍然成立，没有一台机器放得下。但放得下模型的单位从一台机器变成一个家。模型仍然要切分，只是切分留在家里的快速链路上；跨互联网的只有整个请求。代价是每一家都要凑齐这样一组。只有一台小机器的人不能为这个模型出力，只能提问，或者分享放得下的小模型。

**一个数字**：十个家庭，每家自己用 5%（约每小时 14 个请求）。若允许回答平均比立刻得到空闲机器时晚 5 s，它们还能服务约 160 个外部用户，每个外部用户和一个家庭问得一样多（设备慢 1.5 倍时约 155，每小时约 10 个请求）；这时每台机器 86% 的时间在忙，100 个请求里有 5 个要等 22 s 以上。各家同时答多个请求时约 260 个（近似）。换成 2×Strix Halo 是约 135 个，但每小时只有约 4 个请求。以上假设请求全天均匀地随机到达。若一天里同样多的外部请求都集中在 6 小时内，只能服务约 40 个（每人每天约 340 个请求）；各家自己也集中在这段时间用时约 32 个。每天只问 30 个问题的人，在这 6 小时里可以有约 460 个。所以人数主要取决于每人问多少，以及高峰有多集中，而不是网络。160 这个数用模拟核对过（平均等待 4.9 s）。

一处偏保守：2×Strix Halo 同时答几个请求时只算一批，分成两批会更快。没有考虑：别人能看到请求内容、找空闲家庭所需的时间。机器关闭见 19.8。

### 19.7 没有做的

- **锁定的完整预测表有一处错误和一处缺漏**，表保持原样，更正写在 `home_links_extra_predictions.txt`（`--extra`，在完整设置的任何运行之前写下）。错误：8×RTX 张量切分的 1 x 143（4090）和 1 x 312（5090）放不进内存。Qwen3-235B 只有 4 个 KV 头，8 台机器要把缓存存两份，我只检查过按层切分的容量。放得下的最多是 93 和 200 个请求。仿真器不接受这种切分（KV 头数不能被机器数整除），所以 8×RTX 的张量切分全部只有计算值。缺漏：2×Strix Halo 在 30 ms 下的按层切分。
- 完整预测在试点之前锁定。如果试点表明公式与仿真的定义不同，会说明原因并另写一版，不改这一版。19.1 中 36 人的数只算生成，不含提示；完整预测表含提示。两种切分都没有计算让一组通信时另一组计算，这对慢链路上的张量切分偏悲观。
- RTX 台式机每次求和还要同步显卡和主存，这个时间没有找到实测，所以 8×RTX 加 100 Gbit/s 网卡的数（97 和 109 token/s）是上限，不是预期。两台 Strix Halo 用 vLLM 的公开测量方向一致：gpt-oss-120b、最多 64 个请求时，直接内存访问是一台的 1.63 倍，两种 TCP 是 1.14 和 1.46 倍。文件没有说明链路，所以没有拿来核对公式。
- Wi-Fi 时延的随机波动没有计入；张量切分每轮都要等最慢的一条消息，所以实际会更慢。

### 19.8 有人关机时，转发整个请求还行不行

（本节的数已不在页面上，由 R7 的仿真代替：这里每家一次只答一个请求，那里最多 24 个。公式本身已由 R7 的试点核对，见 19.11 第 7 点。）

脚本 `homes_off.py`（计算，不是仿真器运行；`--check` 用独立的逐请求小模拟核对，约 25 s）。预测存在 `homes_off_predictions.txt`，同一份数据在 `homes_off.json`。机器、请求和时延与 19.6 相同（4×Mac mini M5 Pro，回答 12.7 s；慢设备 17.9 s；切分到四家、单向 30 ms 时 91 s 和 106 s）。

**结论**：建议仍然成立，但有两个条件。第一，要有约十个或更多的家庭；三家不够。第二，等 22 s 还没有空闲家庭的请求必须转去别处（例如 API），不能一直排着。十家各开机 80% 的时间时，能服务的外部用户从 170 降到 130；如果没有人离开，从 161 降到 82 – 99。固定的四家切分一个模型，在同样条件下只有 41% 的时间能工作。最坏的情况是外部用户提问时大多数家庭正好关机：十家在这段时间只有 35% 开机时，人数从 396 降到 53。

**公开数据**（志愿计算的机器，2006 – 2008 年，不是今天的 Mac mini；参加者自愿，所以可能偏高）：平均开机 81% 的时间（33 万台，https://arxiv.org/pdf/cs/0602061 ）；CPU 可用的时间平均 62%，每段平均 20 h、中位数 8 h，四成机器在 80% 以上（11 万台，81% 在家里，https://mescal.imag.fr/membres/derrick.kondo/pubs/kondo_grid08.pdf ）。后一篇还说欧洲几国在 21 时到 6 时比最高时少约 20%，美国几乎没有昼夜差别。因此 80% 和 4 – 12 h 有依据，50% 是悲观情形，95% 是乐观情形。

**假设**（没有来源的标 *）：各家独立开关*；每段开关时长为指数分布（公开的拟合更不均匀，见下）；每家自己的请求占开机时间的 5%*，关机时不提问*，和外部请求排同一队*；一次只答一个；关机立刻丢掉正在回答的请求，该请求排到最前面，在另一家从头开始；22 s 后离开*；立刻知道哪家空闲*；开机后立刻能用，不计装入 132 GiB 模型的时间*。

**公式**。$c$ 家，每家开机比例 $a$，每段平均 $m$，回答平均 $S$，外部用户 $n$，每人和每家自己都占 $o=0.05$。

- 开机的家数 $k\sim\mathrm{Bin}(c,a)$。**已证明**：只要各家独立，与时长的分布无关。
- 给定 $k$，负载 $\rho_k=o(n+k)$，$\lambda=\rho_k/S$，$\mu=1/S$，等待超过 $\tau=22$ s 就离开（M/M/k+D，**已证明**）：等待的密度 $\lambda p_{k-1}e^{-(k\mu-\lambda)v}$（$v\le\tau$），离开的比例 $\lambda p_{k-1}e^{-(k\mu-\lambda)\tau}/(k\mu)$，$k=0$ 时为 1。对 $k$ 求平均是**近似**，依据是 $m\gg S$。
- 没有人离开时，(开机家数, 请求数) 是 Markov 链，用矩阵几何方法精确求解（指数时长下**已证明**；只有「超过 22 s」的比例把等待期间的 $k$ 当作不变，**近似**）。
- 一次回答被打断：在一家里 $\frac{S/m}{1+S/m}$，切分在四家 $1-e^{-4T/m}$（$T$ 是切分后的回答时间）。开机期间的关机频率 $1/m$ 与分布无关（**已证明**），这两个概率用了指数分布。
- 固定的四家能工作的时间是 $a^4$（**已证明**，要求独立）。四家都开机时，任何一家单独也开机，所以每家都有整组机器时，切分能工作的时候转发整个请求必然也能工作（**已证明**，不要求独立）。

**1. 能服务多少外部用户**（每人和一个家庭问得一样多；至多 5% 的请求 22 s 内找不到家庭，平均等待至多 5 s；括号内是慢设备）：

| 开机时间 | 3 家 | 10 家 | 30 家 | 10 家，没有人离开（每次开 1 / 4 / 12 h） |
|---|---|---|---|---|
| 100% | 43（37） | 170（168） | 542（538） | 161（155） |
| 95% | 37（31） | 159（159） | 510（506） | 144 / 142 / 139 |
| 80% | 19（15） | 130（130） | 418（417） | 99 / 90 / 82 |
| 62% | 0（0） | 90（85） | 314（314） | 53 / 42 / 35 |
| 50% | 0（0） | 60（55） | 247（248） | 27 / 18 / 9 |

19.6 的 161 是没有人离开时的数；允许离开后同一条件给出 170，两列要各自比较。「没有人离开」差得多，是因为开机的家庭太少时请求会堆积，之后要很久才清完：十家 80%、130 个用户时，35% – 37% 的请求等待超过 22 s，平均等 55 – 172 s。

**2. 与切分在四家相比**

| 每次开机 | 整个请求：从头开始的回答 | 切分在四家 | 每天问 30 次的人多久遇到一次（整个 / 切分） |
|---|---|---|---|
| 1 h | 0.35% | 9.6% | 9 天 / 8 小时 |
| 4 h | 0.09% | 2.5% | 38 天 / 1.3 天 |
| 12 h | 0.03% | 0.8% | 113 天 / 4 天 |

| 开机时间 | 固定的四家能工作 | 十家中任意四家能组成一组 |
|---|---|---|
| 50% | 6% | 83% |
| 62% | 15% | 96% |
| 80% | 41% | 99.9% |
| 95% | 81% | 100% |

转发整个请求时，从头开始使最慢 5% 的回答只晚 0.2 s 以内（慢设备 0.35 s）；这 5% 约在 45 s 以后，由等待和回答长度决定。切分时，如果马上有另一家接替，1 h 的情形从 91 s 变为约 134 s。右列对切分有利：如果任意四家都能马上组成一组（每家要存有任意一段层），切分的可用时间就不再是问题。那时剩下的缺点是一次回答 91 s 而不是 13 s，以及更常被打断。

**3. 一天之内的变化**（假设：外部用户每天问 30 次，全部在同样的 6 小时内；各家自己的请求也在这 6 小时内）：

| 这 6 小时开机 / 其余时间 | 3 家 | 10 家 | 30 家 |
|---|---|---|---|
| 100% / 100% | 97（57） | 396（279） | 1280（900） |
| 95% / 75%（晚上开，夜里关） | 83（48） | 372（262） | 1204（848） |
| 80% / 80% | 40（20） | 302（215） | 987（698） |
| 67% / 84%（公开的夜间降幅） | 3（0） | 245（164） | 807（572） |
| 35% / 95%（提问时多数关机） | 0（0） | 53（29） | 389（274） |

除第一行外，每家全天平均都是 80%。所以决定人数的是提问时段的开机比例，不是全天平均。

**4. 什么时候不再有用**

- 要有 95% 的时间至少一家开机：开机 95% 要 1 家，80% 要 2 家，62% 要 4 家，50% 要 5 家。任意四家组成一组的切分要 5、7、10、13 家。但前者每家要四台机器，后者每家一台，所以按机器数计切分反而少（80% 时 7 台对 8 台，50% 时 13 台对 20 台）。
- 至少服务一个外部用户所需的开机比例：3 家 64%，10 家 26%，30 家 10%。达到始终开机时一半人数：3 家 82%，10 家 60%，30 家 54%。固定四家的切分要 98.7%。
- 按 22 s 离开的规则，转发整个请求的平均时间不超过 22 + 13 = 35 s，总比切分的 91 s 短，所以先失效的总是「5% 找不到家庭」这一条。没有人离开时则可能更慢：上面 130 个用户、每次开 4 h 的例子平均要约 185 s，但切分的那一组关机时同样要等几小时。

**与小模拟的比较**。第一张表（允许离开）在模拟之前写好，核对 10 种情况：离开的比例相差至多 0.2 个百分点，平均等待至多 3%，最慢 5% 至多 1%，从头开始的比例至多 2%。每段 1 h、开机 50% 或更低时公式略偏乐观（4.94% 对 5.12% ± 0.05%），30 家时略偏悲观（1.46% 对 1.33%）；原因应是开关频繁时队列来不及稳定，没有单独验证。所以 1 h 时 60 人会略超过 5% 的界。开机时长换成公开拟合的 Weibull 分布（形状 0.393），结果几乎不变（3.95% ± 0.09%）。

「没有人离开」的表是在第一次模拟之后才加的，因为那次模拟显示这个假设影响很大。公式的第一版没有计入被打断的回答丢掉的时间，在 130 人、1 h 时给出 33.6%，模拟是 35.1% ± 0.14%；补上后是 34.5%。剩下的 0.6 个百分点没有解释。然后写下人数表，再在 6 个没有模拟过的点上核对：超过 22 s 的比例相差至多 0.25 个百分点，都在两个标准误差以内。切分的可用时间和打断比例相差不到 0.1 个百分点；最慢 5% 的公式只计一次重来，1 h 时少 3 – 4 s。

**没有做的**：各家同时关机（停电、同一时区、节假日；只有第 3 点近似地包括）；开机后装入模型的时间；各家自己的请求优先；一家同时答几个请求；2×Strix Halo；关机前把正在写的回答答完（会消除几乎所有的从头开始）；切分重组所需的时间，以及切分能同时服务多少人。

**界面用的说明**（不含公式；已不在页面上）：

> Homes switch off, and passing whole requests still works, if about ten homes or more take part. If each of ten homes is on 80% of the time, they can serve 130 outside users who each ask as much as one home, instead of 170. An answer rarely has to start again: about once in 1,100 answers if homes stay on for 4 hours at a time. A model split over four fixed homes works only while all four are on, which is 41% of the time, and with the same 4-hour stretches 1 in 40 of its answers is cut off. Two things matter most: how many homes are on in the hours when people ask, and that a request goes elsewhere if no home is free within 22 seconds. Without that second rule, requests pile up and ten homes serve only 82 to 99 users. These are calculations. Homes are assumed to switch off independently of each other; old measurements of volunteers' computers found them on 62% to 81% of the time.

### 19.9 一次只有一批在路上（盲测，更正 R6 的一个前提）

脚本 `one_batch.py`（`--check` 与逐条消息的重放核对，最多差 0.06%；`--pairs` 是 R2 的两台台式机；`--json` 给页面）。预测存在 `one_batch_predictions.txt`，在看到 experimenter 的整次运行之前写下。

**前提**：19.5 让几组请求同时在不同机器上（R6 称为「llama.cpp as it is today」）。如果程序等所有机器都做完一步才开始下一步，任何时刻只有一台机器在算。

**公式**（**已证明**，前提是所有请求在同一批，上下文长度取回答中点 1250）。$n$ 个请求，$p$ 台机器，$c_i(n)$ 是第 $i$ 台做一步的时间，$a=8192$ 字节（16 位），$\delta+\sigma$ 和 $r$ 同 19.2：

$$T(n)=\sum_i c_i(n)+p(\delta+\sigma)+(p-1)\frac{n a}{r}$$

- 每人速度 $1/T$；生成时总速度 $n/T$；整次运行 $\dfrac{500\,n}{F+499\,T}$，$F$ 是最后一个首 token。
- 电费 $\dfrac{p\,P_\text{空闲}\,(F+499T)+(P_\text{负载}-P_\text{空闲})\,B}{500\,n}$，$B$ 是各台计算时间之和。同时计算的机器至多一台。
- 硬件费与 19.5 相同，除以更低的总速度。RTX 另加显卡与主存之间的拷贝。
- 与几组同时在路上相比，有两个相反的作用：计算不再重叠，但权重每步只读一遍，所以计算用电更少。机器多、链路时延占得多时（8×RTX）前者大得多；只有两台机器、请求很多时后者可以更大：2×Strix Halo、275 个请求时一批是每人 0.96 token/s，5 组是 0.39。所以没有一般的先后。

**提示怎样处理**（假设）。表中 `first_s` 把全部提示当作一遍，与仿真器的一组相同。llama.cpp 默认一次最多取 2048 个 token，分成 512 个一份。

**更正（由 experimenter 发现，2026-12-23）**：第一张表的 `first_s_fours` 让 4 份提示在各台机器上重叠。依据只是 RPC 设备声明支持异步和事件，这是错的。提交 7013832 的源码里，两台服务器之间没有异步拷贝（`ggml-rpc.cpp:1424`、`:1112`）；主机用会阻塞的读和写转交中间结果（`ggml-backend.cpp:2303-2310`），而读之前上一台要先算完（`ggml-rpc.cpp:2247`）。所以只有最后一台还在算上一份时，下一份才能开始。四份重叠只适用于一台机器里的几张显卡。更正后，$k$ 份提示、每份走完一遍要 $t$、最后一台的计算占其中 $c_p$：

$$F=k\,t-\big(k-\lceil k/4\rceil\big)\min(c_p,\ t-c_p)$$

其中每 4 份等一次最后一台，因为提示读完时程序需要结果（**假设**）。更正的等待时间和成本在 `one_batch_prompts_corrected.txt`（`--prompts`），原表不变。每人的速度不受影响。同样的原因，把一份设得更小也不能让生成时几台机器同时工作。这些都只是读源码，没有运行。

**主要数值**（36 个请求；1 Gbit/s 以太网，2×Strix Halo 用 USB4；括号内是慢设备；首 token 是「一遍 / 更正后的分份」，成本按一遍计）：

| 机器组 | 每人 token/s：一批 | R6 的几组 | 最后的首 token，s：一批 | 几组 | 电费：一批 / 几组 | 3 年总成本：一批 / 几组 |
|---|---|---|---|---|---|---|
| 4×Mac mini | 2.0（1.35） | 3.5（2.3） | 97 / 80 | 41 | 0.11 / 0.15 | 2.3 / 1.2 |
| 2×Strix Halo | 1.5（1.0） | 1.8（0.85） | 120 / 75 | 90 | 0.22 / 0.28 | 2.1 / 1.7 |
| 4×Strix Halo | 1.4（0.98） | 2.4（1.1） | 127 / 106 | 47 | 0.25 / 0.39 | 4.1 / 2.3 |
| 8×RTX 4090 | 4.0（3.0） | 9.0（7.3） | 25 / 35 | 5.2 | 0.37 / 0.39 | 3.2 / 1.5 |
| 8×RTX 5090 | 5.7（4.4） | 10.9（9.3） | 25 / 29 | 5.1 | 0.32 / 0.32 | 4.3 / 2.0 |

最高负载：8×RTX 4090、143 个请求是每人 2.8（1 Gbit/s）到 3.4（10 Gbit/s），不是 5.2 – 5.8；3 年总成本 1.0 – 1.7 美元（两种读提示的方式），不是 0.68 – 0.75。llama.cpp 一次最多 256 个序列（`LLAMA_MAX_SEQ`），所以 275、312 和 948 个请求它本来就不能同时服务。

**哪些结论反过来**：8×RTX 4090 用 llama.cpp 每人 4.0 – 4.3，低于四台 Mac mini 张量切分的 6.7（张量切分本来就只有一批，不受影响）；R5 中「145 W 且慢设备仍低于 0.58 美元」不再成立（30 ms、36 个请求时是 1.15 – 1.19）；Q4 的 1.6 倍（65 个 token 的回答）变为约 0.9 倍，3.4 倍（256 个 token）变为约 1.9 倍（见下）。R2 的比例见预测文件：至多 64 个请求、16 位、256 个 token 时，两台 RTX 4090 从 1.9 – 3.5 倍变为 1.75 – 2.6 倍；32 位、65 个 token 时从 0.9 – 1.7 变为 0.7 – 1.7 倍。

**Q4 的两台台式机**（`one_batch.py --q4`；Q4 研究自己的设备 `gpu_desktop`、30 ms、100/300 Mbit/s、每段一次启动、首 token 至多 30 s、每 token 至多 1 s）：与两台各自工作相比的吞吐倍数。

| 回答 | 几批（Q4） | 一批，研究的设置 | 一批，每条消息加 7 ms | 一批，32 位 | 一批，32 位加 7 ms |
|---|---|---|---|---|---|
| 65 个 token | 1.65 | 0.90 | 0.88 | 0.73 | 0.71 |
| 256 个 token | 3.44 | 1.90 | 1.81 | 1.50 | 1.44 |

16 位时最好的一批是 19 个请求，256 个 token 时 63.24 token/s，对 33.30。已核对：仿真器在同一场景给出相同的 63.24；几批的两个数与研究文件相差不到 0.1%（`--check`）。llama.cpp 发送 32 位隐藏状态，每条消息约多 7 ms，所以最后一列更接近它。每条消息加 7 ms、并像 R2 那样每层算九次算子启动，得到的是 59.7 token/s（1.79 倍）；Q4 的研究没有这两项，两边不能混着比。

**有没有程序允许几批在路上**：vLLM 的源码（2026-12-23，提交 2a092f0，`max_concurrent_batches`）在异步调度时允许 `pp_size + async_scheduling_depth − 1` 批。异步调度在执行后端支持时默认打开，深度默认是 2，所以默认比机器数多一批；关闭时与机器数相等。多出的一批是为了盖住程序自己的准备时间，本节的估算仍按每台机器一批。它在两台 DGX Spark 上的公开实测，以及对 8×RTX 的含义，见 19.10。所以「几批」的结果更像是这类程序的上限，不是 llama.cpp 的现状。

**19.6 – 19.8 不受影响**：Mac 是张量切分，一批；Strix Halo 的同时回答本来就按一批计算（19.6 说「分成两批会更快」，若只能有一批，这句不适用）；其余都是一次只答一个。

**没有计入**：llama.cpp 传 32 位（表中有一列）；机器多于两台时中间结果经过主机转发，会再增加传输（8×RTX 4090、1 Gbit/s、同时改用 32 位时，每人约从 4.0 降到 3.4，36 个提示约从 35 s 升到 80 s，估算）；新请求中途加入。

**界面用的说明**：

> llama.cpp works on one batch at a time: while one computer runs its layers, the others wait. For one person this changes nothing. With 36 requests at once, eight RTX 4090 desktops then give each user about 4 tokens/s instead of 9, and four Mac mini over Ethernet 2 instead of 3.5. Electricity per token falls a little, because the model is read only once per step, but the computers cost about twice as much per token. A program that keeps several batches on their way could reach the higher figures. All of this is calculated.

### 19.10 vLLM 的公开实测：时延、重叠损失，以及 8×RTX 的新估计

脚本 `vllm_pairs.py`（各选项见文件开头）；实测的均值存在 `vllm_pairs_measured.json`（arXiv 2611.20289，提交 808c89c0，MIT），给页面的表是 `vllm_pairs.json`。

**结论**
- 8×RTX 4090、10 Gbit/s、36 个请求：最慢的用户 11 token/s（7 – 18），旧估计是 9 – 16、最差 7。结论不变，依据从假设的时延换成了实测。
- 三年总成本能否低于 API 的 0.584 USD/百万：**说不准**。143 个请求时是 0.62（0.28 – 1.15），跨在 API 价格两边。只看电费则在整个范围内都低于 API（0.22，0.09 – 0.40）。
- 24 GB 的卡上，从 vLLM 0.35.0 起，36 和 56 个请求即使 vLLM 自己占用 5.2 GiB 也装得下；143 个只有在它自己占用少于约 2.3 GiB 时才装得下。更早的版本每张卡多占 2.3 GiB：36 和 56 个要求它自己少于 3.7 和 3.0 GiB，143 个装不下。
- 每条消息的时延比假设的 1 – 7 ms 短：TCP 约 1.7 ms，RDMA 约 0.2 ms。
- 「两批重叠只得到约 0.8」不是常数，不能直接搬到八台。它来自 vLLM 的调度，重放能算出来。
- 8×RTX 从未有人测过。下面第三步是估计，不是实测。

**第一步：盲测**（`--blind`，锁定在 `vllm_pairs_predictions.txt`；`--against` 对比）。设备只用 llama.cpp 公布的 DGX Spark 速度。预测 / 实测：

| 切法 | 请求 | 实测 ms | 实测总 token/s | A 每 token 时间 | A 总速度 | B 每 token 时间 | B 总速度 |
|---|---|---|---|---|---|---|---|
| PP=2 | 1 | 91.5 | 10.3 | 0.72 | 1.24 | 0.70 | 1.24 |
| PP=2 | 4 | 155 | 24.0 | 0.76 | 1.27 | 1.08 | 0.86 |
| PP=2 | 16 | 301 | 51.8 | 1.23 | 0.81 | 1.45 | 0.65 |
| PP=2 | 64 | 608 | 106.6 | 1.63 | 0.60 | 1.79 | 0.54 |
| TP=2 | 1 | 60.2 | 15.3 | 0.61 | 1.49 | 0.60 | 1.49 |
| TP=2 | 16 | 209 | 73.1 | 1.57 | 0.65 | 1.42 | 0.69 |
| TP=2 | 64 | 518 | 124.1 | 1.56 | 0.63 | 1.38 | 0.72 |

实测值是三次运行的均值；页面用中位数。TP=2 的第一次运行慢约 10%（64 个请求：115、128、128 token/s），所以页面在这里写 128，A 的比值是 0.61。仿真器在同样设置下与公式（`vllm_pairs_simulator.txt`）的 34 组结果最多相差 0.035%（experimenter 报告）。

A 是 R6 的方法（各组互不干扰），B 是 vLLM 调度的重放。一个请求和 64 个请求的四个实测值事先已知，**不算盲测**；时延与损失的中位数也事先已知。R6 用的 1.5 倍修正在一个请求时合适（实测是 1.43 倍），请求多时方向相反：我们太悲观。原因有三个，都是看到数据之后找到的：
1. vLLM 用 4 位算术读提示，比按 llama.cpp 计费的快；提示的 3.8 倍修正在这里是错的。
2. 一批请求共用的专家比「均匀选择」多得多。测量的提示全是同一段人造文字的片段，所以这个作用被夸大了。
3. B 假设一步最多读 8192 个提示 token；论文说明实际是 2048。锁定的表没有改。

**第二步：时延与损失**（`--compare`）
- **时延**（一个请求时 PP=2 减一台，除以两条消息；实测之差，假设两段计算之和等于一台）：TCP 八个模型，中位数 1.69 ms，1.3 – 3.9，另有一个 −2.9；RDMA 十四个模型，中位数 0.24 ms，−0.2 – 1.9。下文拟合 Qwen3-235B 时仍用 0.3 ms，两者之差只占一步的约千分之一。TCP 用 vLLM 0.19，RDMA 用 0.29，所以差别不只来自网络。
- **损失**（PP=2 的总速度除以两台各自服务一半请求）：4 – 64 个请求的中位数是 0.75 – 0.87，与任务中的 0.8 一致；最低 0.65（TCP）和 0.71（RDMA）。只用所有请求真正同时运行的数据：Nemotron 3 Super NVFP4 全部去掉，因为它的容器最多同时运行 4 个请求（论文也排除了它；先前写的 0.52 由此而来），TCP 上 Qwen3-32B 单机 64 个请求也去掉。
- **机制的检验**：只用一台机器的数据拟合三个量（每步时间的系数、每个上下文 token、每个提示 token；MoE 再加「有效专家数」），时延取自一个请求，然后让重放预测 PP=2。8 个模型文件、11 组（TCP 7、RDMA 4）、2 – 64 个请求：预测 / 实测的中位数 1.00，范围 0.78 – 1.20。所以损失大部分由调度解释：一批里有提示时，另一批要等。
- **能不能外推**（`--loss`，重放，**近似**，超过两台没有实测）。相对于每台都装得下整个模型、各自服务一份请求：

| 机器 | 每台请求 | 陆续到来 | 同时到来（R6） |
|---|---|---|---|
| 2 | 4 / 16 | 0.81 / 0.85 | 0.92 / 0.96 |
| 4 | 4 / 16 | 0.69 / 0.74 | 0.86 / 0.92 |
| 8 | 4 / 16 | 0.54 / 0.67 | 0.77 / 0.84 |

  所以 0.8 对 R6 的「同时到来」偏悲观，对八台陆续到来偏乐观。不依赖调度的界：上界 1；下界是一次只有一批（下表最后两列）。提示很短时所有请求会进入同一步，此后一直是一批，机器轮流工作（`--check` 有这个例子）；vLLM 从 0.35.0 起为此限制每步的提示量，但下限是 4096 个 token；这些机器默认每步最多 2048 个，所以这个限制不起作用，下面的速度对 0.29 和 0.35 的调度都一样。

**第三步：8×RTX 用 vLLM**（`--rtx`；1000 个提示 token、500 个回答 token，同时到来；32 位中间结果；时延 1.7 ms 加网线）。Qwen3-235B 每步的时间取自两台 DGX Spark 的实测（拟合的总速度误差 −9% 到 +6%），再除以两种机器的实测比：同一个程序和模型（vLLM、gpt-oss-20b），RTX 4090 每步快 3.4 – 4.6 倍，读提示快 2.9 倍（chenboju/llm-serving-benchmark，提交 ff45c47a）。然后做两处修正：
- **读提示**：2.9 倍是两台机器都**不用** 4 位算术时的比（vLLM 用 Marlin 运行 gpt-oss，论文表 VIII）。Qwen3-235B 在 DGX Spark 上用了 4 位算术，RTX 4090 没有。在 Spark 上，NVFP4 文件相对于 16 位文件的实测加速：Qwen3-Next-80B 的首 token 时间 1.95 倍（最接近的 MoE 模型），Llama-3.1-8B 每个提示 token 2.9 倍。两个文件的权重和缓存大小也不同，所以这不全是 4 位算术的作用。所以 RTX 4090 对 Spark 的比取 1.5（主值）、1.0（最低）、2.9（最高）。RTX 5090 有 4 位算术，只在最低情形里除以 1.95。
- **缓存**：页面假设的 GPTQ 文件应当没有 8 位缓存所需的缩放系数（没有逐个文件核实），因此 RTX 4090 的主值和最低值改用 16 位缓存，最高值用 8 位。同一模型在 Spark 上，16 位缓存使每个上下文 token 的时间变为 2.4 倍（RDMA）或 2.6 倍（TCP）；按字节应为 2 倍。RTX 5090 用 NVFP4 文件和 8 位缓存，最低值用 16 位。

主值（最低 – 最高）：

| 机器 | 链路 | 请求 | 最慢用户 token/s | 最后一个首 token s | 电费 USD/百万 | 3 年总成本 | 5 年总成本 | 只有一批：每人 token/s | 只有一批：首 token s |
|---|---|---|---|---|---|---|---|---|---|
| 8×RTX 4090 | 1 Gbit/s | 36 | 9.5（6.1 – 14.9） | 9.0（7.7 – 11.2） | 0.42（0.26 – 0.64） | 1.46（0.94 – 2.26） | 1.05（0.67 – 1.61） | 3.3 | 53 |
| 8×RTX 4090 | 1 Gbit/s | 56 | 7.9（5.0 – 12.9） | 12.5（10.7 – 15.4） | 0.35（0.19 – 0.56） | 1.16（0.69 – 1.82） | 0.84（0.49 – 1.31） | 2.5 | 84 |
| 8×RTX 4090 | 1 Gbit/s | 143 | 4.8（2.9 – 8.2） | 28（24 – 35） | 0.23（0.10 – 0.41） | 0.74（0.41 – 1.27） | 0.54（0.28 – 0.93） | 1.2 | 222 |
| 8×RTX 4090 | 10 Gbit/s | 36 | 10.8（6.6 – 18.4） | 3.5（2.2 – 5.8） | 0.41（0.25 – 0.62） | 1.32（0.78 – 2.12） | 0.95（0.57 – 1.52） | 4.7 | 22 |
| 8×RTX 4090 | 10 Gbit/s | 56 | 9.2（5.5 – 17.0） | 4.9（3.0 – 8.1） | 0.34（0.18 – 0.55） | 1.03（0.55 – 1.70） | 0.75（0.40 – 1.24） | 3.8 | 34 |
| 8×RTX 4090 | 10 Gbit/s | 143 | 6.2（3.3 – 13.4） | 11.4（6.8 – 18.7） | 0.22（0.09 – 0.40） | 0.62（0.28 – 1.15） | 0.46（0.20 – 0.85） | 2.1 | 92 |
| 8×RTX 5090 | 1 Gbit/s | 36 | 13.2（7.2 – 20） | 7.4（7.0 – 9.5） | 0.35（0.20 – 0.65） | 1.77（1.15 – 3.21） | 1.20（0.77 – 2.18） | 4.7 | 43 |
| 8×RTX 5090 | 1 Gbit/s | 312 | 4.3（2.2 – 5.8） | 49（46 – 65） | 0.11（0.06 – 0.29） | 0.60（0.42 – 1.24） | 0.40（0.27 – 0.86） | 0.9 | 411 |
| 8×RTX 5090 | 10 Gbit/s | 36 | 15.9（7.9 – 28） | 1.9（1.5 – 4.1） | 0.33（0.19 – 0.63） | 1.48（0.85 – 2.93） | 1.02（0.59 – 2.01） | 8.1 | 12 |
| 8×RTX 5090 | 10 Gbit/s | 312 | 7.8（2.9 – 14.6） | 13.1（10.1 – 29） | 0.10（0.04 – 0.28） | 0.37（0.19 – 1.02） | 0.26（0.13 – 0.72） | 2.6 | 114 |

最低和最高把所有不利或有利的假设放在一起，不是置信区间。最大的不确定是共用专家（`--text`）：主值取 64 个，由 gpt-oss-120b 在真实对话上的实测得到（总速度在 4 个请求以上误差 −5% 到 +16%），假设 Qwen3-235B 的比例相同；最低取均匀选择（128 个）；最高取人造文字的 24 个。RTX 5090 对 4090 的比（每步 1.27 – 1.74，提示 1 – 1.74 倍）部分是假设。

**每个假设单独的作用**（`--why`，8×RTX 4090、10 Gbit/s，其余取主值）：

| 改动 | 36 个：token/s，首 token，3 年成本 | 143 个：token/s，首 token，3 年成本 |
|---|---|---|
| 主值（读提示 1.5 倍，16 位缓存） | 10.8，3.5 s，1.32 | 6.2，11 s，0.62 |
| 读提示 2.9 倍 | 11.1，2.2 s，1.28 | 6.5，7.2 s，0.59 |
| 读提示 2.0 倍 | 11.0，2.8 s，1.30 | 6.3，9.2 s，0.60 |
| 读提示 1.0 倍 | 10.6，4.9 s，1.35 | 5.9，15 s，0.65 |
| 8 位缓存 | 11.4，3.5 s，1.25 | 6.8，11 s，0.56 |
| 两处都不修正（第一版） | 11.7，2.2 s，1.21 | 7.1，7.2 s，0.53 |

读提示的比几乎只改变等待：近似与它成反比；总成本只变几个百分点。

**等待短的原因**主要是多批重叠，不是读提示快。同样的参数、一次只有一批时，36 个请求等 22 s 而不是 3.5 s；读提示按 2.9 倍算是 14 s 对 2.2 s。

**显存**（`--memory`；最满的一张卡，每个请求 1500 个 token；驱动报告 23.64 和 31.36 GiB，vLLM 用其中 0.92）。94 层分成首尾各 11 层、中间各 12 层。每个请求 0.034 GiB（16 位）或 0.017 GiB（8 位）。**词表随版本不同**（查了 v0.29.0、v0.30.0、v0.34.0、v0.35.0 的 `qwen3_moe.py`）：0.35.0 起只有第一台存输入词表、最后一台存输出词表；此前每台都存两张，每张 1.16 GiB。实测也是这样：PP=2 每台 66.09 GiB，TP=2 每台 64.98 GiB。GPTQ 权重因此是 14.5 或 16.8 GiB。

装得下的条件：vLLM 自己占用少于（GiB）

| 卡、文件、缓存 | 请求 | 0.35.0 起 | 此前 |
|---|---|---|---|
| RTX 4090，GPTQ，16 位 | 36 | 6.0 | 3.7 |
| 同上 | 56 | 5.3 | 3.0 |
| 同上 | 143 | 2.3 | 0.0，装不下（0.34 用整张卡时 1.9，很紧） |
| RTX 4090，GPTQ，8 位 | 143 | 4.8 | 2.5 |
| RTX 4090，NVFP4，8 位 | 143 | 3.0 | 0.7 |
| RTX 5090，NVFP4，8 位 | 312 | 7.2 | 4.9 |
| RTX 5090，NVFP4，16 位 | 312 | 1.8 | 装不下 |

0.92 是 0.33.0 及以前的默认值。0.34.0 起默认用整张卡，按实际空闲的显存决定缓存大小：上面各值加 1.9（RTX 4090）或 2.5 GiB（RTX 5090），再减去桌面上其他程序的占用。这里保守地仍用 0.92。

vLLM 自己要多少：一份公开日志（NVIDIA 论坛 375602，vLLM 0.23，RTX 4090 加 5070 Ti 按层切分）给出 0.94 × 24 − 13.46 − 7.64 ≈ 1.5 GiB；日志没写是哪张卡，但这两个数放不进 16 GB 的卡。那次没有编译计算图，最多 2 个请求，所以是偏低的值。审阅者在 DGX Spark 上算得 5.2 GiB；共享内存会多算，同一论坛（353523）在同样的程序和模型下，Spark 比 RTX 5090 多 3.5 GiB。因此，**从 0.35.0 起，36 和 56 个在 1.5 – 5.2 GiB 的整个范围内都装得下；143 个很可能装得下，但余量不到 1 GiB，没有实测。更早的版本：36 和 56 个按 1.5 GiB 装得下，按 5.2 GiB 装不下；143 个装不下。** 装不下时 vLLM 会让一部分请求等待或重算，速度会低于表中的值。RTX 5090 的 312 个超过 vLLM 默认的 256 个同时请求，要调高 `max_num_seqs`。

**调度的时间**已经包含在 Spark 每步的实测时间里，但没有当作第一台机器上的单独限制。8×RTX 4090、10 Gbit/s 时每批的间隔是 12 ms（36 个请求）和 20 ms（143 个）；计划一批的时间若超过它，速度就由调度决定。

**可检验的预测**：把 DGX Spark 的测量换成不同主题的真实提示，稠密模型的速度不变，Qwen3-235B 在 64 个请求时变慢；PP 从两台增加到八台、请求陆续到来时，相对份额从约 0.8 降到 0.54 – 0.67；在 RTX 4090 上，提示越长，首 token 越接近按 1.5 倍而不是 2.9 倍计算的值，生成速度几乎不变。

**顺带**：TP=2 在 Qwen3-235B 上全程快于 PP=2（一个请求 60 对 92 ms，64 个请求 124 对 107 token/s）。每次求和的时间按「计算正好减半」倒推：RDMA 21 – 78 µs，TCP 150 – 360 µs（上限，因为启动时间不减半）。19.6 前后为没有 MLX 的机器假设的主值是 21 µs：按 80 µs 算，两台 Strix Halo 经 USB4 直接内存访问是 17 而不是 20 token/s。

**给页面的说明（英文）**: "vLLM has been measured on two small computers that share this very model. The network cost little: about 2 ms for each message over an ordinary network connection. The two computers did not overlap perfectly, because one has to wait while the other reads a new prompt; they delivered roughly 80 percent of the ideal. From these measurements we estimate about 11 tokens per second for each of 36 users on eight RTX 4090 desktops (7 to 18), after a wait of about 4 seconds (2 to 6). The wait is short mainly because the computers work on several groups of requests at once. With 143 users at a time, the full cost comes out close to the cheapest API price, so it cannot be told which is lower; and it is likely, but not certain, that so many requests fit into the memory of these cards, and only with vLLM 0.35 or later. Nobody has measured eight such desktops."

**没有做的**：没有 RTX 上 Qwen3-235B 或任何跨机器 vLLM 的实测；vLLM 自己占用的显存只有一份公开日志，没有同样模型和请求数的数字；读提示的 1.5 倍来自另一个模型在 Spark 上的比，不是 RTX 4090 的实测；没有查 vLLM 能否在这些卡上装载这个 4 位文件。

### 19.11 很多家庭互相转发整个请求，一家同时回答几个（R7，盲测）

脚本 `many_homes.py`（计算；`--check` 用我自己的逐请求小仿真核对，约 40 s）。锁定的预测是 `many_homes_predictions.txt`，在看到 experimenter 的任何结果之前写下。每一步的时间取自 `experiments/home_times.json`（引擎运行）。每家 4×Mac mini M5 Pro，Thunderbolt 5。

**结论**
- 一家最多同时回答 24 个时，十家各开机 80% 的时间能服务约 480 个用户（每人每小时 14 个请求，合每小时约 6800 个），至多 5% 不合格。一次只答一个时是 130 个。以上是请求全天均匀时；按公开的一天曲线、以最忙的一小时为准（lead 的决定），约 196 个（仿真约 208 个），以全天为准约 255 个。
- 要 16 token/s，只能约 200 个。一家同时有 5 个请求时，每人就降到约 16 token/s；31 个时降到约 5。
- **每家的上限很重要**。上限 96（公式 19.6 的旧值）时没有人离开，但 520 个用户里 17% 的请求慢于 5 token/s；上限 24 时不合格的是 7%。
- 决定结果的是「能用的家数 × 每家的吞吐」对「高峰的请求率」。十家全开、500 个用户时，同时关掉 29% 以内没有人会因此一直找不到家。
- 不需要中心：开机 80% 时，随机问 2 家就够，前提是开着的家大多没有满；问不到就 2 s 后再问，问 1 家也够。

**符号**。$P$：读一个提示的秒数（0.946）；$t(n)$：$n$ 个请求各得一个 token 的一步；$G=499.5$：第一个之后的 token 平均数；$N$：每家上限；$\lambda$：总请求率；$k$：开着的家数；$a$：开机比例；$v$：要求的速度。

**1. 一家的吞吐和速度**（均值**已证明**，Little 定律；前提是一直有 $n$ 个请求，提示逐个读，读时别人都停）
$$r(n)=\frac{n}{nP+G\,t(n)},\qquad \text{速度}=\frac{1-r(n)P}{t(n)}$$
极限：$P\to0$ 时速度是 $1/t(n)$；$n=1$ 时 $r=1/(P+Gt(1))$，即 19.6 的一次一个。

**慢于 $v$ 的比例**：长度 $L$ 的回答要做 $w=(L-1)t(n)$ 秒，每来一个新提示停 $P$ 秒。停 $m$ 次的概率是 $\lambda_h w(\lambda_h(w+mP))^{m-1}e^{-\lambda_h(w+mP)}/m!$（$n$ 不变、提示为 Poisson 时**已证明**）；用在这里是**近似**，因为 $n$ 会变，而且满的家只在有人离开后才来新提示。偏差：几乎满时**高估**，最多 1.7 倍。短回答最容易不合格，因为一次停顿占的比例大。

**2. $k$ 家开着**（**近似**）：请求总去人最少的家，所以各家至多差一个；总数是生灭过程。都满时排队，等 22 s 离开，与 19.8 相同，只是服务率换成 $k\,r(N)$。再对 $k\sim\mathrm{Bin}(c,a)$ 平均。离开的比例与小仿真相差 1 个百分点或 3 个标准误差以内；慢于 16 的比例在 1% – 50% 之间最多高估 10 个百分点。所以「480 个用户」和「200 个用户」都略偏悲观。

至多 5% 不合格的用户数（上限 24 时合格 / 上限 5 时 16 token/s）：

| 家数 | 开机 100% | 80% | 62% |
|---|---|---|---|
| 3 | 198 / 86 | 109 / 41 | 0 / 0 |
| 10 | 672 / 313 | 484 / 216 | 331 / 143 |
| 30 | 2024 / 976 | 1556 / 730 | 1152 / 528 |
| 100 | 6720 / 3312 | 5328 / 2576 | 4064 / 1936 |

每家分到的用户数从 3 家的 36 增加到 30 家的 52、100 家的 53（80%）。所以约 30 家之后，再多的家几乎只是按比例增加。

**3. 一起关机**（流体极限，家很多时**已证明**；家少时偏乐观）。$K$ 家开着，其中 $q$ 同时关掉，关掉期间离开的比例
$$\max\Bigl(0,\;1-\frac{(1-q)K\,r(N)}{\lambda}\Bigr),\qquad q^*=1-\frac{\lambda}{K\,r(N)}$$
$q<q^*$ 时没有人因此离开（$\lambda$ 里各家自己的请求也随 $q$ 减少，脚本已计入）。十家：300 个用户 $q^*=57\%$，500 个用户 29%；500 个用户、关一半，离开 30%（小仿真 28%）。另外被打断的请求有 $qKn$ 个（500 个用户关一半约 51 个），它们几乎都会低于 5 token/s（**猜想**，没有单独核对）。家回来之后，排队最多是 22 s 的请求，清完约需 $22\lambda/(K r(N)-\lambda)$，500 个用户约 1 分钟（**近似**）。如果没有 22 s 的规则，关掉 $T$ 秒之后要再等 $T(\lambda-\lambda')/(\lambda_{\max}-\lambda)$，其中 $\lambda'$、$\lambda_{\max}$ 是关机期间和之后的能力，上例关 1 小时要再等约三刻钟。

**4. 没有中心**。随机问 $d$ 家，其中开着的家有 $b$ 已满，全部落空的概率
$$\bigl(1-a(1-b)\bigr)^d,\qquad d_{\min}=\Bigl\lceil\frac{\ln 0.05}{\ln(1-a(1-b))}\Bigr\rceil$$
家很多且各自独立时**已证明**；有限家数时略偏悲观（不重复抽取），但十家时 $b$ 的波动使实际落空更多（小仿真 11.5% 对 10.1%）。隔 2 s 重问一次相当于 $d$ 加倍（**近似**）。

| 开机 | 都不满 | 一半满 | 九成满 |
|---|---|---|---|
| 95% | 2 | 5 | 31 |
| 80% | 2 | 6 | 36 |
| 62% | 4 | 9 | 47 |
| 50% | 5 | 11 | 59 |

所以随机问的代价在没有满的时候很小，接近满时很大。家很多、开机 80% 时，每家能服务的用户从完美名单的 53 降到问 2 家的 43，再问时 47（平均场，**近似**，偏悲观）。

**旧名单**：名单每 $s$ 秒更新一次，每秒 $\lambda$ 个请求从 $F$ 个空位里随机选，$x=\lambda s/F$。多试的次数在 $\frac{x}{2(1+x)}$ 和 $\frac{-\ln(1-x)}{x}-1$ 之间（**近似的上下界**）。每次多试只花一次往返（60 ms），所以 $x<0.5$ 时几乎没有代价；$x\ge1$ 时名单在更新前就用完了。注意：若所有人都按旧名单去「人最少的那家」，$s$ 秒内的请求会挤到同一家（**没有计算**），所以应当从名单里随机选。

**5. 时区**（家很多时**已证明**）：各时区人数和家数相同，高峰能多服务的用户是 $\max_h f(h)/\max_h \bar f(h)$，$f$ 是一天的请求曲线，$\bar f$ 是各时区移位后的平均。上限是高峰与平均之比。对假设的余弦曲线（0.4 – 1.6）：相邻四个时区 1.02 倍，0、6、9 小时 1.19 倍，相隔 12 小时 1.6 倍。对公开的曲线（BurstGPT，一个公开服务的请求记录，231 天的平均，包括周末，高峰是平均的 2.4 倍，由 experimenter 提供）：相邻四个时区 1.15 倍，0、6、9 小时 1.31 倍，相隔 12 小时 1.54 倍，三个相隔 8 小时的时区 2.11 倍。跨一个大陆的好处因此有限，但曲线越尖越大。家少时增益更大一些，因为合起来的家也更多。

**6. 一天的曲线**（`--day`，约 3 分钟；锁定在 `many_homes_day_predictions.txt`，同样在看到结果之前写下）。每个小时单独按第 2 点计算（**近似**，前提是队列几分钟内就稳定）。十家开机 80%、上限 24、所有人在同一时区：全天至多 5% 不合格时能服务约 255 个用户，要求最忙的一小时也至多 5% 时约 196 个，而请求全天均匀时是 484 个。300 个用户时全天 9.6% 不合格，最忙的一小时 29%（我自己的小仿真：全天 8.3%）。

**7. 与试点比较**（experimenter 的逐请求仿真，每种 32 个 seed，`runs/studies/r7-homes/pilot.json`；锁定的文件没有改）。离开的比例在全部情形下相差不到 1.4 个百分点（上限 24 时不到 0.7），A 和 6 小时窗口的情形几乎相同。

| 十家，80% | 预测 | 试点 |
|---|---|---|
| 一次一个，130 个用户，离开 | 3.74% | 3.78% |
| 上限 24，520 个用户，合格 | 92.6% | 93.3% |
| 上限 96，520 个用户，合格 | 83.4% | 83.6% |
| 上限 24，800 个用户，离开 | 29.8% | 30.3% |
| 一天的曲线，300 个用户，最忙的一小时不合格 | 29.5% | 27.1% |

三处差别，原因都在公式这边：
- **从头开始的比例偏低**（800 个用户 0.30% 对 0.59%）：是我的错误。我把「离开」扣了两次，而且按所有请求计，对方按已回答的计。正确的是 $W/m$，$W=N/r(N)$ 是一次回答的停留时间：上限 24 时 0.60%（试点 0.59 – 0.61%），上限 96 时 1.32%（1.33%）。对用户数没有影响。
- **慢于 5 的比例偏高**：满的家只有在别人答完之后才来新提示，读提示时又没有人会答完，所以停顿次数比假设的更均匀。改正后（`--corrected`，**已证明**，前提是家一直满）没有被打断的回答里是 3.9%，试点是 3.88 – 3.94%。被打断的回答几乎全都太慢，因此第 3 点的猜想与试点一致。
- **慢于 16 的比例偏高**（300 个用户 47% 对 36%，超出我写的 10 个百分点）：公式让一次回答按平均频率被新提示打断，但新请求总去更空的家。我自己的仿真里，8 家时正在进行的回答只遇到平均频率的 76%（260 个用户）和 84%（300 个），只有一家时约为 1，这时公式是准的。代入这个实测的比值后，每家的平均请求数是 4.34（仿真 4.35），慢的比例在 21% – 31% 之间（仿真 24%）。这个比值是测出来的，没有推导。

所以用户数略偏悲观：试点里 500 个用户时不合格 5.4%，5% 的界线约在 494 个（插值），预测是 484 个。最忙一小时的界线预测是 196 个；补跑的 180、200、220 个用户（`runs/studies/r7-homes/theory.json`）合格 98.2%、96.3%、93.1%，插值约 208 个，按 95% 区间约 203 – 213 个。

**可检验的预测**：(a) 用户数从 260 增到 520，上限 24 比上限 96 的合格比例高约 9 个百分点，而 130 和 260 时两者相同；(b) 合格比例随同时关掉的比例 $q$ 先不变，过了 $q^*$ 后直线下降；(c) 相邻时区几乎没有增益。

**没有做的**：按公开数据的回答长度；家庭用户自己的一天曲线；开机后装入模型的时间；各家自己的请求优先；慢设备、以太网和 Strix Halo；旧名单加「人最少」的规则；家很少时的时区增益。

**界面用的说明**（不含公式）：

> A home can answer several people at once, and this matters more than anything else in this question. If each home takes at most 24 requests at a time, ten homes that are on 80% of the time can serve about 480 people who each ask 14 times an hour, instead of 130 with one request at a time. If they ask mostly at the same hours, as in the public request record of one AI service, ten homes can serve only about 200 people if the busiest hour has to work as well. Each of them then gets at least 5 tokens per second. For the speed of a data center, 16 tokens per second, a home can take only about 5 at a time, and ten homes serve about 200 people. It is better to send a request elsewhere than to squeeze it in: without a limit nobody is turned away, but more answers become too slow. No central list is needed as long as most homes have room: asking two homes at random is enough. These are calculations, not measurements.

### 19.12 家在路由器后面，彼此不一定连得上（R7，仅第 1 – 4 点是盲测）

脚本 `home_routers.py`。第 1 – 4 点的预测锁定在 `home_routers_predictions.txt`，写下之后才看到 sim-engineer 的连接表；第 5 点在选定 Yggstack 之后补算（`home_routers_helpers_predictions.txt`），那时已经看过他们没有时延的试跑；第 6 点更晚（`home_routers_owners_predictions.txt`），写在 experimenter 用自己的仿真重复之前。公开数据的来源见下表；没有自己测量。

**结论**：决定结果的不是「多少对能连上」，而是「难连的家」占多少，以及有没有一家从外面连得到、一直开着、肯转发的。没有转发时，十家里只要有一家难连、一家可直达，最忙一小时合格的比例在任何负载下都低于 95%。有一个一直开着的转发者，R7 的结果不变。转发只有文字，普通家庭的上行带宽够用。

**三类家**（用户自己的路由器也按同样比例分类，这是**假设**）：$o$ 从外面连得到；$n$ 普通（对所有目的地用同一个外部端口）；$h$ 难连（每个目的地换端口）。规则：有一方是 $o$，或双方都是 $n$，就能直接连。能直接连的对数
$$p = 1-h^2-2h(1-o-h)$$
规则来自 Tailscale 文档的表，是**近似**：ProbeLab 对普通一类实测只有 83% 成功，对换端口一类有 40%（作者自己存疑）。

**1. 负载很低时仍然失败的比例**（在上述规则和独立开关机下**已证明**）。十家，每家开着的概率 $a=0.8$，随机问 3 家，2 s 后再问 3 家。能连到的 $m$ 家里开着 $J\sim\mathrm{Bin}(m,a)$ 家：
$$F_m=\mathbb E\left[\left(\binom{10-J}{3}\Big/\binom{10}{3}\right)^{2}\right]$$
按用户类别平均。这个比例不会因为负载降低而消失。同样的 $p$，若每一对各自碰运气，失败少得多：1 家可直达、2 家难连时 $p=0.68$，按家分类 12.1%，按对独立 2.1%。原因是难连的用户只能去 $o$ 的那一家，重问也没用。

**2. 没有转发时的上限**（家很多，按平均量**已证明**）：难连用户的请求只能由 $o$ 类承担，所以每家每小时的请求数不超过 $490\min(1,\,o/h)$，不管用什么办法找家。$o=10\%,h=20\%$ 时是 245，低于 R7 的 310。

**3. 十家的结果**（我自己的逐请求小仿真，负载取最忙一小时的，按一天平均的每家每小时请求数标注；误差约 ±1 个百分点）：

| 十家中（可直达 / 难连） | 180 直接连 | 180 有转发 | 310 直接连 | 310 有转发 | 降到 95% 的负载：直接 / 转发 |
|---|---|---|---|---|---|
| 都能连 | 99.4% | – | 96.6% | – | 325 / – |
| 1 / 1 | 93.4% | 97.2% | 89.9% | 94.3% | 30 以下 / 292 |
| 1 / 2 | 87.2% | 95.4% | 84.0% | 92.5% | 30 以下 / 210 |
| 2 / 2 | 92.4% | 98.6% | 88.5% | 95.7% | 30 以下 / 318 |
| 3 / 2 | 95.8% | 99.2% | 91.5% | 97.8% | 233 / 333 |
| 3 / 5 | 86.2% | 98.9% | 72.9% | 97.8% | 30 以下 / 333 |
| 1 / 2，转发者一直开着 | – | 99.4% | – | 96.6% | – / 325 |

核对：都能连时 310 得 96.6%，R7 已发表的「问 3 家，再问一次」是 96.7%。每对各自碰运气时，$p$ 降到 0.7 仍几乎不变，0.6 时界线降到 245，0.5 时任何负载都不合格。

只有一家转发、而它 20% 的时间关着，难连的用户就约有 20% 失败。所以要么三家以上能转发，要么转发者一直开着；转发不需要那四台 Mac，一台小电脑就够（**判断**，没有测）。请求若知道哪些家连得到、只问这些，低负载时有帮助（1 / 2 时 88.0% 变 95.9%），高负载时没有。

**4. 转发多少字节**（**估计**，没有测量；按最贵的情形：每个 token 一个包，每个包都有确认）：一段文字在线路上 418 字节，确认 167 字节。1000 token 的提示加 279 token 的回答（R7 请求记录的平均值），去 62 kB、回 126 kB。转发者每个字节收一次、发一次。一家的请求全部经它转发，310 次/小时：平均上行 0.13 Mbit/s，最忙一小时 0.31，24 个请求同时在写时 0.89，每月 42 GB。用一半上行，5 Mbit/s 能在最坏时刻供约 3 家，20 Mbit/s 约 11 家，37.6 Mbit/s（德国中位数）约 21 家。

**5. 选定 Yggstack 之后：两家都不是可直达的，数据就全部经过转发者**。这时难连和普通没有区别，只有可直达的家数 $k$ 重要（`--helpers`）。

- **没有转发者开着的时间**是 $(1-a)^k$（各家独立时**已证明**）。开机 80% 时 $k=1,2,3$ 为 20%、4%、0.8%，每次平均 60、30、20 分钟；开机 62% 时 38%、14%、5.5%，低于 1% 要 5 家。这段时间里只有自己家和可直达的家能回答。各家若在夜里一起关，实际更差（没有算）。
- **十家合格的比例**（180 / 310 次每小时，小仿真；请求随机问十家，不先问自己家，提问者与各家同样分类，更正和分开的数见第 6 点）：$k=1$ 为 81.6% / 80.0%，$k=2$ 为 96.3% / 93.9%，$k=3$ 为 98.8% / 97.3%。
- **转发者的上行**（**估计**，所有请求都转给别家，每段文字在线路上 495 字节，其中网络自己的 100 字节是**假设**）：310 次/小时，最忙一小时和最坏时刻，3 家 0.4 / 1.2 Mbit/s，10 家 3.1 / 9.2，30 家 11 / 32，100 家 39 / 113。各家只拿出一半上行，37.6 Mbit/s 时同时要开着的转发者：10 家以内 1 个，30 家 1 – 2 个，100 家 3 – 7 个；20 Mbit/s 时 1、2 – 4、4 – 12 个。
- **凑不凑得齐**：若可直达的只有 8%，十家里至少有三家的概率是 4%，至少一家 57%。所以小组必须自己安排：开一个端口，或者放一台一直开着、从外面连得到的小电脑。
- **多出的时延**（**预测**；实测 0.36 s，见第 7 点）：单程 60 ms 时，到第一个字多 0.24 s，要新建连接时 0.48 s；对 30 s 的界线可以忽略，写字的速度不变。
- **丢包**：每家到转发者只有一条 TCP 连接，丢包 1% 时约为 $\frac{\text{段长}}{\text{往返}}\sqrt{3/(2q)}$（Mathis 1997，**近似**）：单程 60 ms 约 1.2 Mbit/s，满的家要写 0.75；单程 100 ms 约 0.7，不够。这时文字会变慢。

**6. 自己有家的人和没有家的人要分开**（`--owners`）。第 5 点里每个请求都随机问十家，只适合没有这种电脑的人。`home.py` 默认自己家先答（`own_first`），只有自己家关着或满了才需要转发者。这里两种人都不能从外面连到。各家独立开关、开机 80%；自己家关着的主人仍能从别的设备提问（**假设**：程序得在一台一直开着的小设备上，否则自己家关着时全部失败，至少 20%）。

负载很低时失败的比例（**已证明**，前提同上；$F_{o,c}$ 是有 $o$ 家可直达、$c$ 家不可直达时，至少一家可直达的开着、但问两轮都落空，或者没有可直达的开着的概率）：没有家的人 $F_{k,10-k}\approx(1-a)^k$；主人平均
$$\frac{(1-a)\left[k\,F_{k-1,10-k}+(10-k)\,F_{k,9-k}\right]}{10}\approx(1-a)^{k+1}+\frac{k}{10}\,a(1-a)^{k}$$
第二项是因为转发者关着时，它的主人自己家也关着。

| 转发者 | 主人：低负载失败 | 主人合格 30 / 180 / 310 | 没有家的人：低负载失败 | 合格 30 / 180 / 310 |
|---|---|---|---|---|
| 十家中的 1 家 | 5.6%（其他九家的主人 4.0%） | 94.2 / 93.4 / 91.2% | 20.0% | 79.9 / 79.6 / 77.7% |
| 2 家 | 1.4% | 98.6 / 97.8 / 94.8% | 4.0% | 95.9 / 95.5 / 93.3% |
| 3 家 | 0.4% | 99.6 / 98.9 / 95.4% | 0.8% | 99.1 / 98.6 / 96.3% |
| 另有一台一直开着 | 0.0% | 99.9 / 99.3 / 95.5% | 0.1% | 99.9 / 99.4 / 96.6% |

表里两种人各跑一次，负载全部来自其中一种。R7 的混合（每家自己一天 30 次，其余来自没有家的人）另见 `home_routers_mixed_predictions.txt`，在 experimenter 问清定义之后、看到其结果之前写下：主人在 1、2、3 家和一直开着时，310 次/小时合格 93.1、95.0、96.5、96.7%；没有家的人 78.2、92.5、95.6、96.1%。没有算的：转发者关掉时，正经它传送的回答会中断，这里让它继续写完；估计影响不到 0.5 个百分点（一次回答不到一分钟，转发者平均 4 小时关一次）。

误差约 ±0.5 个百分点。经过转发者的请求：主人 9 – 20%，没有家的人 69 – 100%（锁定的文件里主人是 8 – 18%，偏低：这一列没有像合格比例那样改正，我的 16 次运行里家开着的时间碰巧是 81 – 82% 而不是 80%；低负载的精确值是主人 12.4、11.8、9.2、20.0%，没有家的人 70.0、76.0、69.2、100.0%，experimenter 的仿真与此相差不到 0.3 个百分点）；所以第 5 点的带宽对主人高估了好几倍。

**转发者不独立地关**：不管怎样相关，没有转发者的时间不超过一家关着的时间 $1-a$（**已证明**，因为「全关」包含于「第一家关」），一起关时取到，再多几家也没用：80% 时 20%，62% 时 38%。损失多少请求还要看是哪些时间：每天 23 – 7 点全关，按 BurstGPT 的一天曲线是 9.6% 的请求。没有家的人这部分全部失败；主人失败 1.9%（自己家仍独立地关 20%）到 9.6%（自己家那时也关）。同样每天关 4.8 小时，在请求最少的钟点是 1.4%，在最多的钟点是 42%。

**7. 与 sim-engineer 的测量比较**（`experiments/homes_program/home_routers/results.json`；reviewer 已核对数字）。

- **字节**：每段文字进出转发者各约 680 字节（含确认），预测 761，高 12%。其中约 40 字节是因为我按 IPv6、他们用 IPv4。第 5 点的速率因此略偏大，不改。24 个回答同时写时也没有合并成更少的包；真模型一步同时写给所有用户，没有测。
- **多出的时延**：60 ms 时 0.36 s，在预测的 0.24 – 0.48 s 之内：每个问题新建一条连接，所以是 $4+2=6$ 个单程。
- **排队**（没有预测到，事后解释）：Yggstack 的端口转发一条接一条地建连接，每条一个往返。经转发者的往返是 $4w$（$w$ 是单程），第 $j$ 条在 $4w(j+1)$ 得到回答。$w=60$ ms 时 12 条同时来，公式是 0.48、0.72、…、3.12 s，实测 0.49、0.73、…、3.15 s。`home.py` 等「有没有位子」最多 1 s，所以 60 ms 时同时来的只有前 3 条来得及，120 ms 时只有 1 条（0.96 s），一有丢包就超时。超时的家还会被当成没有响应，30 s 内不再优先问它。平时同时来的问题很少；一家关掉、它的请求一起重新找家时才会碰到。等 3 s 时，60 ms 可容 11 条，120 ms 可容 5 条。

**给下一次测量的预测**（在测量之前写下）：一家 24 个回答同时写，每段间隔 127 ms，单程 100 ms。一条 TCP 连接在丢包 1% 时约 0.71 Mbit/s，5% 时 0.32；需要约 0.67（每段约 440 字节，**估计**）。所以 1% 时平均速度至少是正常的 95%，但停顿变多；5% 时明显变慢，是正常的 45% – 85%（积压时一条流的几段会合并，所以不到一半是下限；**近似**）。

**丢包的结果**（sim-engineer，各一次，reviewer 已核对数字）。1%：24 个回答全部完成，速度 99 – 101%，与预测相符，每个回答停顿超过 0.5 s 的中位数是 1 次。5%：一个也没有完成。只有 13 个开始，断开之前速度是正常的 53 – 69%；数字落在 45 – 85% 里，但预测是对 24 个同时写说的，**不能算相符**：13 个合起来只有满负荷的约三分之一，低于预测的下限。公式不计超时重发，丢包多时偏乐观；而且我没有预测到停顿 6 s 后 `home.py` 会把对方当成已断开。所以单程 100 ms、满的家，1% 可用，5% 不可用，界线在中间，没有测。有丢包时几段会合并成一个包（每段 591 字节，没有丢包时 702），与预测的方向一致。

**8. 与 experimenter 的独立仿真比较**（`experiments/homes_program/helpers.json`，比较时 sha256 开头 367d6450，后来加了参考情形，现在是 d035ca10；他们按文字定义写的，保存之后双方才看对方的数）。第 6 点的 48 个数，最忙一小时合格的比例最多差 1.1 个百分点，其余 47 个在 0.7 以内。

| 310 次/小时，R7 的混合 | 主人：预测 / 仿真 [95% 区间] | 没有家的人：预测 / 仿真 |
|---|---|---|
| 1 家 | 93.1 / 92.5 [92.2, 92.8] | 78.2 / 77.7 [76.8, 78.6] |
| 2 家 | 95.0 / 96.1 [95.9, 96.3] | 92.5 / 92.9 [92.5, 93.4] |
| 3 家 | 96.5 / 96.9 [96.6, 97.1] | 95.6 / 96.0 [95.6, 96.3] |
| 另有一台一直开着 | 96.7 / 97.2 [96.9, 97.5] | 96.1 / 96.8 [96.5, 97.1] |

- 差得最多的是 2 家时的主人（−1.1）。这个数我自己的误差是 ±0.8，主人的请求只占 0.4%；48 次比较里有一次这样的偏差不意外，所以不另找原因。
- 低负载的公式：62%、3 家时主人 3.4%、没有家的人 6.1%，仿真 3.3 – 3.4% 和 6.1 – 6.2%。
- 夜里 23 – 7 点全关：没有家的人全天失败 10.4%，其中 9.6 是夜里的。主人中，转发者那三家 10.4%，其他七家 2.1 – 2.2%，平均 4.6%。第 6 点的 1.9% 和 9.6% 只算夜里的部分，两种情形都对得上。
- 转发者关掉时被切断的回答不到 0.07%，我估计的是不到 0.5 个百分点。
- 62%、310 次/小时时最忙一小时只有约 80 – 84% 合格。原因主要不是转发者：失败的只有 4 – 7%，其余是开着的家不够、写得太慢或太晚。

结论不变：一家转发、只在 80% 的时间开着时，主人在任何负载都略低于 95%，没有家的人约 80%；三家，或一台一直开着的，两种人到 310 次/小时都在 95% 以上。

**公开数据**（2026-12-24 读取）：

| 数量 | 值 | 来源、时间、对象 |
|---|---|---|
| 直接连成功 | 70% ± 7.1% | Trautwein 等，arXiv 2604.12484；2022 年 12 月，IPFS，212 个志愿者客户端；只算走到打洞这一步的 |
| 同，按类别 | 普通 82.9%，换端口 39.7% | ProbeLab，2026-08-03，3,669 和 536 个 IPFS 节点；按其表合计 59% |
| 从外面连得到 | 8.3% | 同上，43,684 个节点；不是家庭样本 |
| 换端口 | 已确认 3.9%，另有 42.5% 分不清 | 同上 |
| 家用路由器换端口 | 不到 2% 的测试 | Richter 等，IMC 2016，2015 年 10 月 |
| 运营商共用地址 | 17 – 18% 的家庭运营商；约 2% 的线路 | Richter 等；Revelio 2016，5,121 条线路 |
| 家庭上行中位数 | 德国 37.6，美国 57.5 Mbit/s | Ookla，2026 年 5 月，经 ISPreview |

没有找到：近年家庭线路里共用地址的比例；只算家庭的 IPv6 比例；建立连接要多久。厂商说的「超过 90%」没有公布数据，不作为依据。

**可检验的预测**：(a) 没有转发时，合格比例随难连的家数下降，低负载时 1 家可直达、难连 1、2、3 家为 94.0%、88.0%、81.4%；(b) 损失几乎全部落在难连的用户身上（180 时 1 / 2：38.5% 对 99%）；(c) 有三家可转发时，难连的从 2 家增到 5 家没有差别；(d) 十家全部经转发时，可直达的从 1 家增到 3 家，180 次/小时的合格比例从 82% 升到 99%；(e) 单程 60 ms 时，经转发到第一个字多 0.24 s，与负载无关；(f) 丢包 1%、单程 100 ms 时，满的家写不到 24 × 7.9 token/s，60 ms 时可以。

**没有做的**：经转发多出的一段时延（约几十毫秒，对 30 s 可忽略）；转发者断线后的重连；慢设备的 180 次/小时（这里的 180 是快设备的低负载）；只有路由器种类以外的原因（公司防火墙）。

**界面用的说明**（不含公式）：

> Homes sit behind routers, and many routers do not let two homes connect directly. The program we chose does not try: homes that cannot be reached from outside send their data through one that can, a helper. Because the data is only text, this costs little. For ten homes at their limit the helper sends about 3 Mbit/s in the busiest hour and at most about 9 even if every question goes to another home, and the first word comes about a third of a second later than directly (0.36 s in the simulated network with 60 ms between homes). What matters is that a helper is on. If the only one is a home that is on 80 percent of the time, people without such computers get no answer to about one request in five, because they need the helper for almost everything. People who own such a home ask it first and need the helper only while it is off or full: about one request in twenty fails for them, if the device that takes their questions stays on when the large computers are off. With three helping homes both kinds lose less than one request in a hundred this way when the homes are not busy. This assumes that homes switch off independently of each other. If all helpers go off at night, from 23 to 7, more helpers do not help: about 10 percent of the day's requests are asked in those hours, and people without a home get no answer to any of them. Of the owners' requests, about 5 in a hundred over the whole day then fail, most of them those of the helping homes' own people. One small computer that is always on avoids this. Few homes can be reached from outside without preparation: 8 percent in a measurement of computers in a peer-to-peer network, which are not typical homes. So a group has to arrange it. Except for the added time, which comes from a test in a simulated network, these are calculations, not measurements.

### 19.13 真实家庭的所有问题同时出现（R7，盲测）

脚本 `all_problems.py`（我自己的逐请求小仿真，只算最忙的一小时；`--compare` 与保存的结果比较）。预测锁定在 `all_problems_predictions.txt`（sha256 e5d490cc）和 `all_problems_added.txt`（434729fa），都写在看到 experimenter 的任何结果之前。「通常」这一级是在我看过自己第一次计算之后定的（改得较轻），较重的版本保留为单独一级「较差的晚上」；此后各级没有再改。

**结论**（十家，另有一台一直开着的小电脑；每家每小时的请求数，全天平均）

| 级别 | 比最便宜的 API 省电费，从 | 95% 合格，到：预测 / 仿真 [95% 区间] | 16 token/s，到：仿真 |
|---|---|---|---|
| 轻 | 52 | 404 / 412 [406, 419] | 213 |
| 通常 | 31 | 97 / 99 [94, 105] | 40 |
| 较差的晚上 | 27 | 55 / 52 [46, 58] | 16 |
| 严重 | 没有意义 | 任何负载都不到 / 同 | 任何负载都不到 |

- 方案在「通常」下仍成立，但一家只能承担没有这些问题时（346）的约三成；加上被略去的小问题约为 86（预测 89）。
- **没有转发者时，降低负载没有用**。由普通家庭转发时，「较差的晚上」在试过的任何负载都到不了 95%。$k$ 家转发、各家独立开着的比例为 $a$ 时，没有入口的时间是 $(1-a)^k$（**已证明**），三家、60% 时是 6.4%。三十家、九家转发时不再是问题（限度 68）。
- 单个问题里，较长的提示代价最大：去掉它，限度从 99 升到 175（预测 169）；去掉其他任何一个只到 99 – 120。其中突发、较慢的家、主人使用（120、118、116）比 99 高，超出误差，但彼此分不开；发热 111、开机少 107 与 99 的区间重叠；延迟没有影响。
- 有帮助的（预测 / 仿真）：同一家继续对话 157 / 165，电脑一直开着 160 / 151，开着 89% 的时间 128 / 130，问 6 家 105 / 109，三十家 105 / 108。
- 「严重」时去掉任何一个问题都不够。

**为什么损失不能相加**（**近似**）。多数问题只改变一个量：最忙时的工作量与开着的家的能力之比。能力按因子相乘：开机 $0.74/0.8$、主人使用 0.95、发热 0.93、较慢的家 0.90、提示加倍 0.69，乘积约 0.51，所以 $346\times0.51\approx 175$。仿真是 99，这个乘法**明显偏乐观**：它没有计入突发请求、开着的家数的波动，也没有计入变慢的家要少接请求才能写到 5 token/s。155 次/小时时，六个问题各自单独只损失 0.1 – 1.9 个百分点，合计 2.9；同时出现时损失 13.7。

**与仿真比较**（2026-12-26 最后的文件：十家在「通常」上的各种情形 32 次运行；固定上限、三十家、「严重」去掉一个问题、R7 上只有一个问题的情形 16 次）
- 207 个同一负载下的合格比例：差的中位数 0.4 个百分点，九成在 3.1 以内，平均没有偏向（−0.1）。大于双方误差之和（平方和开方）的有 11 个；用 95% 误差，仅凭偶然预期约 10 个（各数共用种子，并不独立，所以只是粗略的参照）。
- 43 个双方都给出数值的限度里，42 个相差不超过 15%。例外是「30% 一起关」：38 对 51 [44, 55]，**落在对方区间之外**；原因见下。其余的多数也略偏低。
- 四级的限度都落在我写下的范围里。预测「到不了 95%」的情形也都对，只有一个说得太满：一半的家在最忙时一起关，我写「从不」，但只算到 5；仿真在 2 次/小时以下能到。
- 三条「什么会推翻它」和补充文件的三条都没有发生。

**差别的原因**
- **16 token/s 的限度偏低**（轻：168 对 213；单独加长提示的 5 token/s 限度也是，178 对 201）：我的错误，只在相隔很远的两个负载之间连直线。同一负载上的比例中位数只差 1 个百分点；加密负载后是 211 和 205。「30% 一起关」（38 对 51 [44, 55]）和「较慢的家很多」（59 对 69 [63, 73]）也是如此：曲线向下弯，直线总是偏低；加密并按所有请求合计后是 46 和 64，都在对方区间内。
- **「突发很重」和「严重」偏高 3 – 4 个百分点**：我的错误，我对各次运行求平均，而定义是所有请求合在一起；突发时请求多的运行恰好更差。改正后 130 次/小时时为 78.5%（仿真 79.4%），「严重」10 次/小时时 54.5%（55.4%）。
- 其余（一半一起关、只有延迟、一直开着的限度、轻 430）：换种子、多跑几次后在对方区间内，是偶然误差。没有剩下解释不了的差别。
- **小问题合计**：预测使「通常」的限度降 8（97 到 89）；仿真降 13.6 [8.4, 19.7]（99.4 到 85.8，双方各 32 次运行，同一批种子成对重抽）。预测的 89 在仿真的区间 [80.7, 90.6] 之内。预测时漏了多出的 1% 负载；补上后多跑（960 次）是降 8.9 [7.3, 10.5]，与仿真在误差之内一致，但偏小。这里原来写「其中约 3 来自运行次数不同，所以代价约 8 – 10」，**这是错的**：运行次数补齐后，仿真的数没有变。由普通家庭转发时仿真降 19.5（91.1 到 71.6），但区间很宽 [1, 37]；这一情形我没有预测。
- **下限**：不计小电脑时预测 50、29、25，仿真 50、29、26；计入 10 W 后 52、31、26 对 52、31、27。「严重」的下限改了定义（只在合格比例至少 90% 时才找），不能比较。

**这些吻合证明不了什么**
- 双方用同一份引擎步长、请求长度、一天的曲线、功率和价格；这些错了，两边一起错。
- experimenter 在我锁定之前读过我的脚本（没有读预测），之后改了「主人使用」和「固定变慢」两个选项，这两处不完全独立。
- 「同一家继续对话」（预测 157，仿真 165）用的是同一个假设：七个请求里五个只读 35% 的提示，而且那一家总有位子。因此两边吻合只检验了计算，165 应当作**乐观的上限**。**后来（19.14）用真实的对话记录算过：在这份记录上 165 并不乐观，但收益取决于文字多长。**

**没有来源的假设，以及我预期真实情况偏向哪边**（都是**判断**）

| 假设（「通常」） | 真实情况可能 |
|---|---|
| 主人使用 25% 的家，速度 0.8 | 更轻：专门买来的四台电脑很少是日常用机 |
| 长期负载发热，速度 0.93（来源是一家公司的博客） | 更轻：这里的电脑不是一直满载 |
| 提示是 BurstGPT 的两倍 | 更重：较新的记录中位数是几千；但那里编程很多 |
| 十家里三家能从外面连到 | 更重：没有准备时约 8% |
| 离开的家 7 天补上；十家里三家较慢；五分之一的使用时间不接新请求 | 不知道 |
| 突发：10% 的时间两倍请求 | 有依据：BurstGPT 每 5 分钟请求数的方差与均值之比中位数 1.6，这里约 1.4 |

另外，R7 把四台电脑当作一起开关；若四台各自独立开 80% 的时间，一家只有 41% 的时间可用。没有检查的作弊家庭没有仿真：十家里一家按算术会弄坏 10% – 30% 的回答，与负载无关。若每个回答以概率 $c$ 被检查、而且错的必被发现，它平均给出 $1/c$ 个错误回答后被发现（**已证明**，前提如上）。

**没有做的**：较忙的一天只是把限度除以倍数（BurstGPT 第 90 百分位 1.47，「通常」约 67），没有单独仿真；小问题只加在「通常」和 R7 上；内存不够时的情形；隐私。

**界面用的说明**（不含公式）：

> Two simulations, written separately but fed with the same computer speeds, prices and request records, agree closely, and one of them was written down as a prediction before the other had run. So the calculation is probably right, but nothing here has been measured in real homes, and several of the problems had to be set by assumption. Some of these are probably too mild, such as the length of questions, and some too harsh, such as how often owners use the computers, so take "about 85 to 100 requests an hour" as the right size, not as an exact limit.

### 19.14 对话留在同一家（盲测，等待仿真）

脚本 `conversations.py`（只算最忙的一小时，我自己的小仿真），数据 `conversations.json`（由 `conversations_sample.py` 从两份公开记录抽样）。预测锁定在 `conversations_predictions.txt`（sha256 152453a4），写在 experimenter 实现对话之前；完整的情形、范围和反驳条件在那里。锁定前按 reviewer 的检查（#1890）改过四处；更早的草案数字（#1884）作废，从未锁定。

**结论**（十家、「通常」、另有一台一直开着的小电脑；每家每小时请求数，95% 合格的最高负载，5 / 16 token/s）

| 文字 | 每一轮到任意一家，全部重读 | 回到原来那家，满了或关了就去别家 |
|---|---|---|
| 较长的聊天（平均读 3300、写 360 个 token），主情形 | 9 / 6 | 118 / 38 |
| BurstGPT 聊天记录（读 1950、写 266） | 77 / 33 | 209 / 68 |
| 较长的聊天，只发送最近四轮 | 114 / 44 | – |

- 较长的聊天只有留在同一家时才可行：需要读的只剩发送量的 13% – 19%。每次去任意一家时，4% – 5% 的提示本身就要读 30 s 以上，负载再低也只在 95% 上下。
- **现有大小下内存不是限制**：可留的 token 加倍，限度不变（118）；降到系统默认上限时 109，降到 150 000 时 89，40 000 时 42。限度来自写和读的总工作量；很长的新文字则受 30 s 限制：一家最多读约 17 200 个新 token（较慢的家 12 600，都按发热时计）。

**「提示加倍」和「对话」是同一件事。** BurstGPT 第三个文件有对话编号。设第 $k$ 轮的新问题为 $u_k$、回答为 $a_k$，记录的提示长度是 $\sum_{j=\max(1,k-4)}^{k-1}(u_j+a_j)+u_k$：按最近四轮扣除后，97.9% 的后续轮次剩下正的新问题；按三轮是 84%，按五轮是 69%。所以 R7 的 934 个 token 已经含有最近四轮，发送整段对话则约 2000，即 2.1 倍，与「通常」里没有来源的因子 2 相当。**用对话模型时去掉这个因子**，回答的因子也由文字本身决定。窗口丢掉开头后，留下的文字不能再用。

**模型**
- 已留 $K$、新增 $N$ 个 token 的读入时间：$t(K,N)=\max\{t(0,N),\ c+aN+bN(K+N)\}$；快的 Mac 家 $c=0.0161$ s，$a=8.869\times10^{-4}$ s，$b=4.263\times10^{-8}$ s。注意力的运算量在引擎里是 $4\times$ 新 token $\times$ 全部上下文（`transformer.py`），所以 $KN$ 只计一次。$K=0$ 时用引擎核对过（12 000 – 24 000，相差不到 0.01 s）；$K>0$ 是**推导**，等 experimenter 用引擎核对。
- 写一步的时间加上 $e\,(\sum_i L_i-1250\,n)$，$L_i$ 为各请求的上下文，$n$ 为个数，$e=1.652\times10^{-7}$ s（较慢的家 $2.478\times10^{-7}$ s），即每 token 在每台电脑上的缓存字节除以内存速率。
- 每个 token 占 $2\times94\times4\times128\times2=192\,512$ 字节。每台电脑的权重 33.68 GiB，一家剩 $4\times(56-33.68)$ GiB，即 $M=498\,000$ 个 token；系统默认上限（48 GiB）时 319 500。没有扣除读长提示时的临时内存（8000 个 token 时每台约 0.1 GiB）。
- 文字在被挤掉前能留多久（**近似**）：$T\approx M/[2.415\,\ell\,(\bar u+\bar a)]$，$\ell$ 是每家每小时请求数。$\ell=100$ 时主情形约 3.3 小时、聊天记录 5.4 小时，而 95% 的停顿短于 1.9 小时。
- 对话开始的时刻不能直接用请求的日曲线，否则停顿会把最忙的一小时从平均的 2.42 倍摊薄到 2.15 倍，限度会虚高约 12%。`--starts` 给出能还原记录曲线的开始时刻。
- 主情形的两个因子（问题 2.3、回答 1.35）是按平均长度**拟合**的：一个大型 API 中介 2026 年非编程助手的请求平均读 2640 – 3410、写 340 – 480。那里每段对话 6 轮、停顿中位数 47 s，这里 4 轮、约 120 s；6 轮的情形单独预测（145 / 46）。

**比 API 省电费的起点**（flex 价，留在同一家）：主情形 15，聊天记录 24。查过的提供者都没有列出这个模型的缓存价。若全部重复的文字都按输入价的 0.2 倍计（同一家对另一个模型的价格），起点是 46 和 71。两个数是两端：那个中介的同类用户只有 26% – 33% 的输入命中缓存。在后一端，主情形在 16 token/s 上没有可用的范围（46 高于 38）。

**对已发布数字的影响**：`home_times.json` 只到 8000 个 token，更长的按直线外推，引擎在快的家上实际多用 9% – 42% 的时间（12 000 – 24 000）。「通常」里 2.2% 的提示超过 8000。同一批种子下限度降 6%，加上小问题时降 7%：预测 99.4 变为 93 [86, 99]，85.8 变为 79 [73, 86]；没有问题和「轻」不变。

**界面用的说明**（草稿，不含公式）：

> In a long conversation, all earlier text is sent again with every question. If each question goes to a different home, that home has to read everything again, and homes spend most of their time reading. If the next question goes back to the same home, it reads only the new words. The homes have enough memory for this. It does not help with a very long new document: a home needs more than 30 seconds to read about 17,000 new tokens, however few people use it.

**没有做的**：两家各留一份、保存到磁盘；编程助手（平均每次约 89 000 个 token，一家只能留五段）；这些程序在四台 Mac 上是否真能这样保留和丢弃文字；读别人的长提示时，正在写的回答会停顿几秒，平均速度看不出来；最忙一小时以外的变化。同一家会看到整段对话，这不改变数字。

来源：BurstGPT v2.0（CC BY 4.0）<https://github.com/HPMLL/BurstGPT>；Mooncake（FAST'25）<https://github.com/kvcache-ai/Mooncake>；2026 年长度：OpenRouter，State of AI 2026，<https://openrouter.ai/state-of-ai-2026.json>；价格：<https://deepinfra.com/pricing>，缓存价 0.2 倍：<https://docs.deepinfra.com/chat/prompt-cache-retention>。

### 19.15 较轻的模型：gpt-oss-120b 的家（R8，盲测，等待仿真）

脚本 `lighter.py`（用 `conversations.py` 的仿真，换成 `experiments/lighter_times.json` 的步时、内存、功率和价格）。预测锁定在 `lighter_predictions.txt`（sha256 392070ab），完整情形、范围和反驳条件在那里；按最终情形表（#1923）补的情形在 `lighter_predictions_added.txt`。那里写字的附加时间按当时的请求数放大（与仿真一致），重复算的主情形都落在原来的范围内（两台 M5 Pro 在 50 token/s 上除外：3 对「无」，都没有用）。「四台 M5 Pro、单个请求、引擎速度」不是盲测：锁定前已从 #1904 知道它的限度（613、415、163）。

**结论**（「通常」、较长的聊天、回到原来那家、较可能的速度；每家每小时请求数）

| 家 | 16 token/s 合格到 | 比 API 省电费从 | 50 token/s，慢的家可以拒绝 |
|---|---|---|---|
| 两台 M5 Pro 48 GB | 124 | 25 | 无 |
| 四台 M5 Pro 48 GB | 367 | 64 | 68（省钱从 66.5 起，**无法判断**有没有范围；不算缓存价时从 33.5 起，有约两倍的范围） |
| 三台 M6 32 GB | 任何负载都到不了 95% | 23 | 无 |

- 在 16 token/s 上有很宽的可用范围；在数据中心的 50 token/s 上几乎没有。**「和数据中心一样快」没有被支持，也没有被排除。**
- 50 token/s 是**门槛**问题，不是负载问题。一家单独服务一个请求的速度是 $v_1/f\times0.93\times0.8$（$v_1$ 引擎速度，$f$ 实际慢多少倍，后两项是发热和主人在用）。四台较慢的 M5 Pro $v_1=80.6$：$f=1$ 时 60，$f=1.35$ 时 44。低于 50 时，再空闲也不合格，所以要让这样的家拒绝请求。
- 回答前多写 360 个推理 token，16 token/s 的限度降到 57% – 67%。

**引擎的速度偏多少**（事实 + 判断）。`--speeds` 用与引擎相同的公式算公开的单机结果：gpt-oss 在 M5 Pro、M5 Max、M2 Ultra 上，1 – 4 个请求同时时，引擎快 1.14 – 1.46 倍；另一个模型在 M2 Max 上 16 个时 1.6 倍、32 个 2.0 倍、64 个 2.9 倍（只有一家厂商的页面）。主情形取 1.35（到 8 个）、1.6、2.0、2.9，是**判断**。读入相反：新软件比引擎快 1.7 – 1.9 倍，没有计入，对家不利。没有找到这个模型在 M5 Pro 上或分在几台 Mac 上的公开速度。

**模型的数字**
- 留下的文字每 token $36\times2\times8\times64\times2=73\,728$ 字节（引擎：36 层都留全部）。公开配置里 18 层只看最近 128 个 token，真实程序每 token 只需 36 864 字节，另加每段对话 4.7 MB。
- 读入：$t(K,N)=\max\{t(N),\,c+aN+bN(K+N)\}$，$N\ge500$ 时 $t(N)=\max\{t(500),\,c+aN+bN^2\}$；$K=0$ 时 125 – 62 672 个 token 与引擎相差 0.00%。$K>0$ 时 experimenter 用引擎核对了两点（#1930）：$K=24\,000$、$N=2000$ 相同；$K=3000$、$N=500$ 引擎多 0.008 s（6.6%）。引擎实际是 $t(N)+bNK$，两者只在 $N$ 约 500 以下不同，至多差 $bNK$（约 0.02 s），所以两边都没有改。系数用 `--numbers` 打印。
- 价格：较长的聊天每次读 3327（其中 3059 发过）、写 359。缓存价 0.019 把 API 从 0.512 降到 0.359 USD/百万写出 token，四台的省钱起点从 34 升到 64。

**单独一台 M5 Pro 64 GB**（上限提到 60 GiB，预测在 `lighter_predictions_alone.txt`）：单个请求在 16 token/s 上合格到 67，13.5 起省钱；较长的聊天里 4.7% 的请求比它的空间（15 207 个 token）还长，所以停在 92% – 95%，与负载几乎无关。

**没有做的**：推理 token 的数目来自事实问答，不是日常聊天；这个模型在几台 Mac 上能否真的这样保留文字。

**界面用的说明**（草稿，不含公式）：

> This model is lighter: it reads only a small part of itself for each word, so the same homes can serve many more people. At a comfortable reading speed, homes with two or four Mac mini M5 Pro have a wide range of use in which they are both good enough and cheaper than a data center's service. At the speed that a data center gives, that range almost disappears. Whether anything is left depends on how fast the computers really are, and for several of them together nobody has published that.

来源：<https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json>；<https://omlx.ai/benchmarks/performance/rvn43mim>、<https://omlx.ai/benchmarks/performance/8gs1hokm>、<https://omlx.ai/benchmarks/performance/di5d9pub>、<https://omlx.ai/benchmarks/dvl1gurs>；<https://github.com/ggml-org/llama.cpp/discussions/15396>；<https://runsilica.com/>；推理 token：<https://arxiv.org/pdf/2611.41565>。
