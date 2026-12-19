# 协同推理的可检验预测（Q1–Q5）

本笔记给出仿真结果出来之前写下的预测。所有结论都只在「仿真器声明的合成成本模型」内成立，不是对真实硬件的预测。

- 可计算形式：`docs/theory/predictions.py`（只用标准库）。
- 试点参数下冻结的数值表：`docs/theory/pilot_predictions.txt`，由 `uv run python docs/theory/predictions.py` 生成，写下时没有读任何研究结果。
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

**与带宽无关的时延门槛（已证明）**：设各跳时延都是 $d$，则达到速率 $r$ 的必要条件是 $d \le (1/r - C)/S$，$C=\sum_s L_s c_s$。即使设备无限快也要求 $d \le 1/(rS)$：5 token/s 要求 $d \le 200/S$ ms，1 token/s 要求 $d \le 1000/S$ ms。试点参数下（`pilot_predictions.txt`）：

| 集群 | 5 token/s 允许的最大 $d$ | 1 token/s 允许的最大 $d$ |
|---|---|---|
| mini ×2 / ×4 / ×8 | 不可能（任何时延） | 305 / 152 / 76 ms |
| gpu_desktop ×2 / ×4 / ×8 | 50 / 25 / 12 ms | 450 / 225 / 112 ms |

若时延满足三角不等式，还有 $\text{TPOT} \ge C + 2d_{\max}$（token 必须到最远的设备再回来）。仿真器里时延是每条 channel 的自由参数，这个界只在生成器给出的时延满足三角不等式时适用。

**带宽何时重要**：decode 每跳只传 16 KB，$a/B = d$ 的临界带宽是 $a/d$（$d=20$ ms 时约 6.5 Mbit/s）。高于它时 decode 只看时延。prefill 每跳传 $n_p a$（512 token 为 8.4 MB），100 Mbit/s 上每跳 0.67 s，所以带宽影响 TTFT 而基本不影响 TPOT。

**可检验预测**：固定设备，TPOT 对 $d$ 是斜率恰为 $S$ 的直线，截距为 $C$；把带宽从 100 Mbit/s 提到 1 Gbit/s，TPOT 变化小于 $S\cdot1.2$ ms，TTFT 下降约 $(S-1)\cdot 0.6$ s。

**函数**：`pipeline_step`、`pipeline_request`、`max_latency_for_rate`、`tpot_bounds`（返回 `analysis.bounds.Bound`）。

**界面说明（英文）**：*Each new token has to visit every device in turn and then come back to the first one. Its time is the sum of three parts: reading the model weights on each device, one network delay per hop, and sending a small 16 KB message per hop. More devices do not make a single answer faster: they only add hops. Network speed (bandwidth) hardly matters while tokens are being generated; network delay does. Bandwidth matters for the wait before the first token, because the whole prompt is sent across each hop once.*

## 2. 网络免费时的上限

**结果（已证明）**：任何流水并行切分下，单请求 $\text{TPOT} \ge \sum_s L_s w / M_s \ge W / \max_s M_s$。

证明：每个权重张量每个 token 恰被一个算子读一次，该算子耗时不小于其字节数除以所在设备的内存带宽；同一 token 的所有算子在依赖图上是一条链，耗时相加。网络、launch 和算术只会增加耗时。

**负责人的猜测成立**：内存带宽 100 GB/s 的设备跑 38.5 GB 权重，$W/M = 0.385$ s，网络免费也只有 **2.60 token/s**；按 40 GB 算是 2.5 token/s，按精确 4 bit（34.2 GB）算是 2.9 token/s。达到 5 token/s 至少需要 $M \ge 5W \approx 193$ GB/s。gpu_desktop（400 GB/s）的上限是 10.4 token/s，laptop（60 GB/s）是 1.56 token/s。加多少台设备都不改变这个上限，因为流水并行不能并行地读一个 token 所需的权重。

**何时受内存带宽限制**：大矩阵乘的算术时间是 $2P/F$，内存时间是 $Pe_w/M$，所以 decode 受内存带宽限制当且仅当 $n_b \equiv F e_w/(2M) > 1$。mini 为 14，gpu_desktop 为 21，laptop 为 9.4。prefill 在 $n_p > n_b$ 时受算力限制，这时提高内存带宽对 TTFT 没用。

**对 TTFT 的推论（近似）**：mini 上 512 token 的 prefill 光计算就要 14.0 s，超过「可交互」的 10 s 门槛，与网络无关；10 s 内最多约 365 个 prompt token，30 s 内约 1095 个。gpu_desktop 为 2191 与 6574 个。

**可检验预测**：把链路时延设为 0、带宽设为极大，mini 集群的 TPOT 应为 0.391 s（$W/M$ 加 3.6 ms launch 加 2 ms 激活读写），与设备数无关。

**不成立的情形**：结论依赖「每个 token 完整读一遍全部权重」和合成的 $M$。稀疏读取、更低比特的权重、同一 stage 内对多个请求做 batching（第 5 节）都会改变它。它与「token/s ≈ 内存带宽 ÷ 模型大小」这条经验法则一致，但没有用真实设备校准。

**函数**：`weight_read_floor`、`memory_bound_crossover`。

**界面说明（英文）**：*To produce one token the devices must read through all of the model's weights once, one device after another. A device that can read 100 GB per second needs about 0.39 s to get through 38.5 GB, so a single answer cannot go faster than about 2.6 tokens per second, even with a perfect network and however many devices join. Sharing lets a group run a model none of them could hold alone; it does not make one answer faster than a single device with enough memory would be.*

## 3. 张量并行与流水并行

**同步次数（已证明，引擎在 $p=2,3,4$ 的小例子上吻合到 $10^{-4}$）**：每层两次 ring all-reduce，每次 $2(p-1)$ 轮串行的跨设备传输，所以每个 token 的关键路径上有 $4L(p-1)$ 轮，每轮传 $a/p$ 字节。流水并行是 $S$ 轮。80 层时 $p=2$ 为 320 轮，$p=4$ 为 960 轮，而 4 台设备的流水并行是 4 轮。（把 token id 交给其他 rank 的那一轮与 rank 0 的计算重叠，不延长关键路径。）

$$\text{TPOT}_{\text{TP}} \approx \frac{C}{p} + 4L(p-1)\Big(d + \frac{a}{pB}\Big) + \text{all-reduce 本地开销}$$

**张量并行仍有利的条件（近似）**：每轮代价 $d + a/(pB)$ 小于约 $C/(4Lp)$。mini 上 $p=2$ 约 0.60 ms，$p=4$ 约 0.30 ms。即只有同一交换机下、千兆以上的局域网才有利：千兆网的盈亏平衡时延是 0.54 ms（$p=2$）与 0.27 ms（$p=4$），百兆网上任何时延都不利。试点各档的预测 TPOT（mini，$p=2$）：局域网 0.285 s（优于流水并行的 0.391 s），同城 2.0 s，跨国 10 s，跨洲 33 s。

**近似之处**：传输项是下估计。各 rank 错开运行时同一 rank 的两条消息会共享上行带宽，在传输占主导的小例子里引擎比公式慢 5% 到 40%（prefill 最明显）。时延项和计算项是准确的。

**可检验预测**：张量并行的 TPOT 对 $d$ 的斜率是 $4L(p-1)$（$p=2$ 时为 320），是流水并行斜率 $S$ 的 160 倍；两条线在 $d \approx 0.5$ ms 处相交。

**函数**：`tp_sync_rounds`、`tp_step`、`tp_break_even_latency`。

**界面说明（英文）**：*There are two ways to split a model across devices. A pipeline gives each device a block of layers, so a token crosses the network once per device. Tensor parallelism splits every layer across all devices, so they must exchange data twice per layer: hundreds of network round trips per token instead of a handful. It is faster only when devices sit on the same local network (delay well under a millisecond). Across cities or countries it is tens to hundreds of times slower than a pipeline.*

## 4. 与单机溢出（B1）的盈亏平衡

**B1 的耗时（已证明，引擎逐位一致）**：$\text{TPOT}_{B1} = C_1 + W_{\text{over}}/R + m\,\ell_R$，$m$ 是溢出张量个数，$\ell_R$ 是读入路由的时延。prefill 是一步，所以 TTFT 也只多付一次 $W_{\text{over}}/R$。

**盈亏平衡（已证明）**：同类设备、各跳时延相同时，协同更快当且仅当

$$S\,d + (S-1)\frac{a}{B} < \frac{W_{\text{over}}}{R} + m\,\ell_R \quad\Longleftrightarrow\quad d < d^\ast = \frac{W_{\text{over}}/R + m\ell_R}{S} - \frac{a}{B}$$

TTFT 的条件把 $a$ 换成 $n_p a$：$S d + (S-1)n_p a/B < W_{\text{over}}/R$，由带宽决定。

试点参数（溢出 16.51 GB，134 个张量）：

| 基线 | 每 token 重读 | B1 的 TPOT | $d^\ast$（$S=2/4/8$） |
|---|---|---|---|
| mini，SSD 3 GB/s | 5.52 s | 5.91 s（0.17 token/s） | 2756 / 1378 / 688 ms |
| gpu_desktop，主机内存经 PCIe 20 GB/s | 0.83 s | 0.93 s（1.08 token/s） | 412 / 205 / 102 ms |

所以对统一内存的小设备，4 台协同在任何现实的互联网时延下都比 SSD 溢出快 7 到 15 倍（局域网 15 倍，跨洲 100 ms 时 7 倍）；对带独显和大主机内存的台式机，优势小得多：4 台、跨洲时延下只快 1.8 倍，8 台时在 102 ms 打平。

**基线敏感性（需要负责人和 reviewer 判断）**：B1 假设溢出的权重每个 token 都要重新搬进设备内存。对「独显加主机内存」的机器，现实中更强的做法是让 CPU 直接在主机内存里算溢出的层，不搬运：耗时约 $W_{\text{fit}}/M_{\text{gpu}} + W_{\text{over}}/M_{\text{ram}}$，试点参数下约 $0.055 + 0.33 = 0.39$ s，比仿真的 B1（0.93 s）快一倍多，盈亏平衡时延会从 205 ms 降到约 70 ms（$S=4$）。现有 builder 可以把它表达成同一主机内 GPU、CPU 两个 stage 的流水，但 `experiments/scenarios.py` 目前没有 CPU 计算节点。对 SSD 溢出的统一内存设备没有这种更强的做法，结论不受影响。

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

**引擎的调度会带来瞬态（近似）**：引擎默认的 FIFO 按算子就绪时间排序，同时到达同一设备的请求的算子会交替执行，于是它们几乎同时离开，像一团一样走，最初几个 token 的 TPOT 介于 $T_0$ 与 $N\sum_s C_s + D$ 之间。这一团每经过一个 stage 大约拉开一个算子的时间，长期收敛到上面的稳态。所有请求同时到达且 decode 步数少时，测到的吞吐会明显低于公式。

**prefill 阻塞（近似）**：没有抢占和 batching，一个新请求的 prefill 会占住每个 stage $C_{\text{pre},s}$（mini ×4、512 token 时每个 stage 3.56 s），在途请求的某个 token 间隔会多出这么久。新请求到达率乘以 prefill 总计算时间（14 s）超过 5% 时，p95 的 token 间隔由它决定。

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

示例（mini ×4、跨国 30 ms，$T_0=0.515$ s）：每跳平均每 60 s 断 2 s，平均 TPOT 0.577 s，64 token 请求的 p95 为 0.70 s，token 间隔 p99 为 2.8 s；每 600 s 断 10 s，平均 0.549 s，p95 为 0.75 s，token 间隔 p99 仍是 0.515 s。

**仿真语义上要注意的三点**：`markov_capacity` 在 $t=0$ 固定从 `initial_state` 开始，不是平稳起点（公式已按「起点为通」处理）；轨迹只生成到 `horizon_s`，之后容量冻结在最后一个状态，冻结在 0 时运行以 NO_PROGRESS 结束，所以 `horizon_s` 必须大于运行时长；过程挂在 `d{i}/up` 上只影响从设备 $i$ 发出的那一跳。

**可检验预测**：固定 $\pi_{\text{off}}$，把断连从「短而频繁」变成「长而稀少」，平均 TPOT 几乎不变，而请求级 p95 上升、token 间隔 p99 先升后落回 $T_0$。

**函数**：`onoff_transfer_moments`、`markov_transfer_mean`、`onoff_stall_probabilities`、`onoff_tpot_mean`、`onoff_tpot_quantile`、`onoff_itl_quantile`；一般多状态链用 `simulate_markov_pipeline`（抽象模型的 Monte Carlo，不是引擎）。

**界面说明（英文）**：*The message passed between devices for each token is tiny, so a slower link barely matters; what matters is whether the link is up at the moment the token arrives. If it is down, the token waits for it to come back, and every device behind it waits too. Average bandwidth is therefore the wrong number to look at: short dropouts on any one hop stall the whole chain. Rare long dropouts hurt the unluckiest requests most; frequent short ones slow everyone a little.*

### 6b. 设备退出（不进入仿真器，以下是回答它的唯一依据）

**假设**（任何一条不成立，结论都要重算）：
- C1 链上 $S$ 台设备各自独立地以恒定速率 $\nu$ 退出（会话时长服从指数分布，均值 $1/\nu$）。退出的设备经过恢复时间 $T_{\text{rec}}$ 后由一台同样速度、已装好这段权重的备用设备顶替，备用设备同样会退出。于是链的中断是速率 $\Lambda = S\nu$ 的 Poisson 过程。
- C2 退出只丢失该设备上的 KV。已经生成的 token 在客户端保留，不重新生成。
- C3 重建 KV 要对当前上下文重新 prefill，耗时 $\beta\,T_{\text{pre}}$：没有缓存时整条链重算，$\beta=1$；若上游保存了各 stage 的输入激活（每 token 16 KB），只需重算退出的那一段，$\beta \approx L_s/L$。$T_{\text{pre}}$ 取仿真测得的 TTFT（忽略上下文增长）。
- C4 重建期间再有设备退出，重建从头开始。退出瞬间在途的那个 token 作废，平均损失 $T_0/2$。
- C5 单个请求，不与其他请求争用设备；$T_{\text{rec}}$ 不含下载权重的时间。

**结果（在 C1–C5 下已证明，Monte Carlo 吻合到 0.1%）**：记每次退出的代价 $r = T_{\text{rec}} + \beta T_{\text{pre}} + T_0/2$，生成 $m$ 个 token 的无故障时长 $R_0 = T_{\text{pre}} + m T_0$。

$$\Pr(\text{全程无中断}) = e^{-\Lambda R_0},\qquad \mathbb{E}[\text{decode 阶段}] = m\,T_0\,e^{\Lambda r},\qquad \text{有效吞吐比}\ \eta \approx e^{-\Lambda r} \approx \frac{1}{1+\Lambda r}$$

决定结果的只有一个无量纲数 $\Lambda r = S \times (\text{一次重建的时间}) / (\text{单台设备的平均在线时长})$。示例（mini ×4、跨国、256 个 token、$T_{\text{rec}}=10$ s）：

| 平均在线时长 | 全程无中断的概率 | 有效吞吐比（整链重算 / 只重算一段） | 每次退出的停顿 |
|---|---|---|---|
| 10 分钟 | 0.37 | 0.84 / 0.91 | 27 s / 14 s |
| 1 小时 | 0.85 | 0.97 / 0.98 | 同上 |
| 10 小时 | 0.98 | 0.997 / 0.998 | 同上 |

平均吞吐的损失不大，用户感受到的是停顿：在线时长 10 分钟时，六成以上的请求中途会停 14 到 27 秒。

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
| Q3 张量并行 | `tp_step(...).total_s` | 同上 | 斜率 $4L(p-1)$ | 时延主导时 $10^{-3}$；传输主导时引擎慢至多约 40% |
| Q2 | `spill_step`、`break_even_latency_vs_spill` | B1 的 `tpot_s`；两条线的交点 | B1 水平，交点在 $d^\ast$ | $10^{-6}$ |
| Q4 | `closed_pipeline` | 稳态 $N/\overline{\text{TPOT}}$ 与各请求 TPOT | 折线，拐点 $N^\ast$ | 稳态 3%；启动瞬态不适用 |
| Q4 不均匀 | `throughput_split` | 同上 | 按比例切分的平台高于均分 | 同上 |
| Q5 网络 | `onoff_tpot_mean`、`onoff_tpot_quantile`、`onoff_itl_quantile` | 各 seed 的 TPOT 均值与 p95、token 间隔分位数 | 见 6a | 均值 3%，分位数 10%（对抽象模型的 Monte Carlo） |
| Q5 退出 | `churn_completion(ttft, tpot, ...)` | 无（解析） | 输入用仿真测得的 TTFT、TPOT | 不适用 |

`from_scenario(devices)` 把 `experiments.scenarios.Device` 映射成预测函数的输入，自检 B1–B4 用它对过引擎。

多请求实验需要注意：
1. 用 `network_mode="fluid"`。`exclusive` 下一次传输在时延期间独占链路，吞吐上界会变成 $1/(d + a/B)$，这是模型的副作用。
2. 广域 channel 的 `resource_demands` 不要包含设备的内存带宽资源（现在的生成器没有包含，正确）。否则传输在途的整个时延期间，两端设备都不能计算。
3. 要得到干净的稳态，给 `Simulator` 传一个「按 stage 访问 FIFO」的调度器（`check_predictions.py` 里的 `VisitFIFO` 是可用的样例，注意零耗时的 emit 算子要归入最后一个 stage 的访问），或者让请求错开至少 $C_{\max}$ 到达，并丢弃启动瞬态。
4. 随机链路的 `horizon_s` 要大于运行时长。

## 9. 最可能与仿真不一致的地方

1. **多请求的启动瞬态**（第 5 节）。引擎默认调度下，同时到达的请求成团前进，短运行测到的吞吐会低于稳态公式。这是我最有把握会出现偏差的一处。
2. **有独显的主机**。激活要经过 PCIe 两段中转，每跳多两次 5 µs 时延和两次传输；`from_scenario` 已计入，但设备参数或路由一变就要重新核对。
3. **张量并行的传输项**（第 3 节），以及任何多条传输同时共享一条上行链路的场景：公式按不共享计算。
4. **随机链路的多跳近似与起始状态**（6a），以及 prefill 的大传输（8.4 MB）恰好跨越状态切换时，应当用 `markov_transfer_mean` 而不是两状态的小消息近似。
5. **上下文增长**。TPOT 随上下文缓慢上升（每 1000 token 约 3 ms），公式已逐步计入；用单一上下文长度的闭式会有千分之几的偏差。
6. **层数不整除或设备内存不足**时的切分，以及 B1 的 first-fit 溢出顺序：预测照搬了 `experiments/workloads.py` 当前的规则，规则一改就不再一致。

模型本身没有覆盖、因而理论和仿真都答不了的：时延抖动、丢包与重传、动态 batching、抢占、prefill 分块流水、KV 迁移、真实设备的校准。

## 10. 自检记录

`uv run python docs/theory/check_predictions.py`，2026-12-19 运行，全部通过，约 2 分钟。
- A 部分（不用引擎）：闭式与逐算子求和一致；带宽无限、单设备、$p=1$ 的极限；多请求公式对独立的玩具排队仿真；切分最优性对穷举（30 个随机例）；Markov 链路的均值、方差对 Monte Carlo，一般链的常微分方程解对闭式和 Monte Carlo，冻结与快切换两个极限；多跳 TPOT 的均值和分位数对抽象模型的 Monte Carlo；设备退出公式对 Monte Carlo。
- B 部分（引擎，小模型和虚构设备，故意不用研究场景）：流水并行单请求的 TTFT、TPOT 在均分与不均分下逐位一致；张量并行 $p=2,3,4$ 在时延主导时吻合到 $10^{-4}$；单机溢出逐位一致；多请求在两种调度下的稳态吻合到 3% 以内；确定性断连轨迹下的等待时间逐位一致。

自检中改正过的三处初稿错误：张量并行每 token 多算了一轮交接；曾把引擎默认调度下的成团误判为稳态；多跳断连的均值曾直接用平均间隔，高估约 9%。没有做的：没有在 70B 规模上运行引擎；没有用引擎验证随机链路的分布（只验证了确定性断连的语义）；`pilot_predictions.txt` 中的数没有与任何研究结果比较过。
