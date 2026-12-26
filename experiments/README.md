# 可重复实验

所有命令在仓库根目录执行。`runs/` 已忽略，不提交运行产生的大量 trace。

```sh
uv run heterosim run --hardware profiles/hardware/pipeline_oracle.yaml \
  --workload examples/pipeline/workload.json --placement examples/pipeline/placement.json \
  --config examples/environment.json --output runs/pipeline-varying
uv run heterosim replay runs/pipeline-varying
uv run python examples/research.py --output runs/tp-pp-replications
uv run heterosim sweep --hardware profiles/hardware/pipeline_oracle.yaml \
  --workload examples/pipeline/workload.json --placement examples/pipeline/placement.json \
  --budgets examples/memory-budgets.json --output runs/memory-sweep
```

`research.py` 为 TP/PP 使用相同 seed 的相同外生网络轨迹，按独立 run 计算均值、标准误和正态近似区间。三个 seed 只是用法演示，不能据此宣称稳定 P99。固定轨迹标记 C，预生成 Markov 场景标记 D；查询容量不会抽样。配置保存全过程，`replay` 无需重新采样。

汇报需说明：workload 粒度、硬件是否 synthetic、A/B/C/D、路由和 output contract、空间向量、策略、场景数量、失败率、条件下界及假设。`bounds.json` 的目标是从 t=0 起的 finish time；请求窗口 makespan 和 arrival 可能不同。

## 跨地区小设备协同推理研究

研究定义在 `studies.py`，硬件在 `scenarios.py`（全部为合成参数，理由写在注释里），负载与放置在 `workloads.py`。一条命令运行若干研究，写出工作台读取的 `experiments/results/<study>/study.json` 和 `index.json`，完整运行放在 `runs/studies/`：

```sh
uv run python experiments/run_study.py all --jobs 8          # 全部研究
uv run python experiments/run_study.py q1-latency --only pipeline_4/s4-delay30ms-seed0   # 单个运行
uv run python experiments/scenarios.py --output runs/profiles --seed 0                   # 硬件 profile
```

正式数据必须在已提交版本的干净副本里生成，否则 `source_dirty` 为 true、状态记为 pilot：

```sh
git worktree add ../heterosim-formal <commit>
cd ../heterosim-formal && uv sync --locked
uv run python experiments/run_study.py all --jobs 8 \
  --runs-dir <主工作区>/runs --results-dir <主工作区>/experiments/results
```

问题的文字答案写在 `experiments/answers.json`（可选，格式见 `studies.index`），重跑不会覆盖它。

## 实际硬件平台研究（r1、r2）

设备参数及其公开来源在 `hardware_sources.json`，由 `real_devices.py` 换算成仿真设备（换算方法和标定在 `docs/theory/calibration.py`）。多请求研究要测的负载点由 `real_loads.py` 按理论预测器挑选，结果存为 `real_loads.json`；参数或预测器改变后先重新生成它。没有任何数字来自我们自己的实测。

```sh
uv run python experiments/real_loads.py                       # 重新挑选负载点（约 2 分钟，8 进程）
uv run python experiments/run_study.py r1-one-request r1-long-prompt r1-larger-model r1-host-memory --jobs 12
uv run python experiments/run_study.py r2-many-requests r2-bus-speed --jobs 12
uv run python experiments/devices_export.py --jobs 8          # devices.json：设备表和对照公开基准的核对
uv run python experiments/devices_export.py --reuse           # 只跑 runs/checks 里没有的项；仿真器代码没改过时才可用
```

这两组研究和上面的研究一样，正式数据要在已提交版本的干净副本里生成（`git clone` 或 `git worktree add`，`--runs-dir`、`--results-dir` 指回主工作区）。单卡桌面机的长运行在写出 `manifest.json`、`summary.json`、`requests.csv` 后删除 trace，界面上没有回放链接；用记录的 `--only` 命令可重新生成完整运行。

## 混合专家模型研究（r4）

定义在 `moe_studies.py`（三个研究，共 153 次运行；模型尺寸和公开实测结果在 `hardware_sources.json` 的 `moe_checks`）。仿真前写下的理论预测在 `docs/theory/moe_predictions.txt`。单请求、确定性网络，没有随机种子的重复。

```sh
uv run python experiments/run_study.py r4-moe-gpt-oss r4-moe-qwen3 r4-moe-deepseek --jobs 6  # 64 核、另有约 90 负载时约 6 分钟
uv run python experiments/devices_export.py --jobs 6      # 设备表和核对（含 moe_checks）；同样负载下约 35 分钟，最慢的是两项单卡 511 步生成
```

已提交的结果：gpt-oss 和 DeepSeek 的运行来自 4441cad，Qwen3 的运行整组来自 6ec1ca3（该版本改了 RTX 5090 低速内存对照的 PCIe 速度，一个研究只记一个源码版本，所以整组重跑）。三个研究最后在 6d40992 的干净副本里只用 `--reaggregate` 重新汇总。`devices.json` 在 6d40992 上用 `--reuse` 写出，复用 4441cad 的核对运行（仿真器代码未变，且硬件、负载、放置、配置的哈希逐项一致）。

已提交的 r2 结果分两段跑成，代码版本相同（a8eefa7 的干净副本）：第一段的进程在后台任务的 2 小时上限处停止（完成 71/489），第二段复用这 71 个已完成运行（记录从它们保存的 `manifest.json`、`summary.json`、`requests.csv` 组装，逐个核对过源码哈希；抽查 5 个重新仿真，逐字段一致）并跑完其余。之后只用 `--reaggregate` 按当前定义重新汇总，不重跑仿真。完整重跑 `r2-many-requests` 和 `r2-bus-speed` 约需 3 小时（12 进程；64 核机器上另有约 90 的负载时，单卡桌面机输出 256 的运行每个约 25–35 分钟），超过 2 小时上限，请放在不受限的终端里跑，或分批。

## 多请求混合专家模型研究（r5）

定义在 `many_users.py`（一次运行）、`run_many_users.py`（运行全部设置）、`many_users_study.py`（汇总）。设置取自仿真前锁定的理论预测 `docs/theory/many_users_predictions.txt`（已持有上下文、只生成）和 `many_users_prompt_predictions.txt`（带提示词的整段运行）。看到第一批结果后追加的运行单独列在 `many_users_prompt_added.txt`，预测同样写在仿真之前，页面注明它是事后选的。功耗、价格、数据中心公开数据在 `hardware_sources.json` 的 `r5_sources`。单种子、确定性网络。

```sh
uv run python experiments/run_many_users.py --pilot --jobs 6 --runs-dir runs/r5-pilot/runs --results-dir runs/r5-pilot/results   # 试跑
uv run python experiments/run_many_users.py --stage generation --jobs 6           # 只生成
uv run python experiments/run_many_users.py --stage apple --reuse --jobs 6        # 加 Mac mini、Strix Halo 的带提示词运行（上行均分）
uv run python experiments/run_many_users.py --stage rtx --reuse --jobs 6          # 加 RTX 台式机的带提示词运行（上行逐个发送）
```

批次数超过 12 的 RTX 带提示词运行（500 个输出 token 时每个要数小时）不仿真，页面用 `docs/theory/many_users_rtx_calculated.txt` 的计算值并标为计算结果；同样批次、25 或 50 个输出 token 的短运行照常仿真，用来核对计算。页面上任一点的运行可用 `uv run python experiments/run_many_users.py --only NAME` 写出完整产物。

一次运行只保存指标和输入哈希（`runs/studies/r5-many-users/records/`），不保存 trace；页面先展示的设置和部分提示词运行另写完整产物（`full/`），其中三个做 replay。`--reuse` 复用同一源码写出的记录。8 个生成 token 的运行另用 64 个 token 复核。含提示词的电费有两种来源：整段运行直接得到的，和“生成运行加一次提示词计算”合成的；后者漏掉发送提示词时的等待，只在整段运行与它相差不超过 3% 的机器和时延上给出（不同地点的 RTX 台式机一律不给），实际差值写在页面的固定条件里。硬件价格按昼夜使用 3 年和 5 年摊到每百万答案 token，单独成图，不并入电费。

页面上“什么限制了速度”对带提示词的运行按“所有请求都在生成回答 token”的那一段判定（横轴的每用户速度也在这一段测得），阈值和规则同 `many_users.limited_by`。记录里只有整次运行的忙碌占比，所以 `generating_limits.py` 把页面上每个带提示词的运行再仿真一遍，速度、等待、电费、忙碌占比和输入哈希与页面完全一致才写入（`uv run python experiments/generating_limits.py --jobs 6`，记录在 `runs/studies/r5-many-users/generating/`）。`run_many_users.py` 和 `run_wide_states.py r5page` 重写页面时会自动调用它。

## 同一个家里的链路（r6）

链路目录是 `link_sources.json`：每种链路用同一组参数（单向时延、程序另加的时延、收发速率、是否全双工、谁和谁共用、数据是否经主存、时延的抖动、最多几台机器），每个值带来源和依据。`links_export.py` 由它生成页面读取的 `results/links.json`。仿真里用 `scenarios.named_link` 取链路。理论预测和地图公式在 `docs/theory/home_links.py`。

```bash
uv run python experiments/links_export.py
uv run python experiments/run_study.py r6-pilot   # 试点：4 台 Mac mini，三种链路，11 次运行，约 6 分钟
```

试点里走交换机的张量切分运行每个约 600 MB，只保留指标；要在页面里打开其中一个，用该点记录的 `--only` 命令重跑。

完整实验（定义在 `home_runs.py`，选择和运行在 `run_home.py`）：设置取自理论在运行前锁定的 `docs/theory/home_links_full_predictions.txt` 和 `home_links_extra_predictions.txt`，选哪些设置做仿真的规则写在 `run_home.py` 开头，其余只用公式值并在页面标明。多请求的张量切分不做整段运行，而是由两次运行拼成（读 1000 个提示词 token 一次，另一次从 1246 个 token 起再生成 8 个、只取每个 token 的时间），另有三个 64 个输出 token 的整段运行作核对（36 个请求两个，4 台 Mac mini 的 275 个请求一个）。八台机器且每层都切分的情况仿真器不支持，只有公式值；完整表里 143 和 312 个请求的两行放不下内存，按 `home_links_extra_predictions.txt` 改用 93 和 200。后出的预测表替换前表里形状相同的行：`home_links_corrected_predictions.txt` 改正走 Wi-Fi 的张量切分行。

两条后加的规则：一、36 个请求的链式切分在家用链路上另按 `home_links_groups_predictions.txt` 的分组仿真（4 台 Mac mini 和 4 台 Strix Halo 用 4 组每组 9 个，2 台 Strix Halo 用 2 组每组 18 个），页面上每条柱显示两种分组里每用户速度较高的那种并写出分组，另一种列在数值表里；30 ms 的参照和 RTX 台式机只用原分组。二、“设备较慢”让处理器和主存一起变慢（仅对有一部分模型放在主存里的机器有区别）。

页面上的电费加硬件成本按昼夜使用 3 年和 5 年计算，含线缆、网卡和交换机，和两个 API 价格画在同一张图里。

```bash
uv run python experiments/run_home.py --stage 1   # 200 次运行
uv run python experiments/run_home.py --stage 2   # 166 次运行
uv run python experiments/run_home.py --only <名字>   # 重跑一个并写出全部文件
uv run python experiments/home_full_study.py   # 由记录汇总页面数据 results/r6-home/study.json
```

记录在 `runs/studies/r6-home/records/`，同一代码写出的记录会复用。脚本开工时数空闲处理器，最多占一半；磁盘剩余低于 40 GB 时停止。

按层切分、多个请求时，llama.cpp 和 MLX 现在一次只跑一批，所以页面上它们的数值来自另一组仿真（`batches_in_flight.py`，记录在 `runs/studies/r6-batches/`），同时跑多批的 vLLM（8×RTX，估计值，每条消息时延取 1 和 7 ms 两端）也由它仿真。汇总脚本要求这些记录和 `run_home.py` 的记录来自同一版代码，所以两组要在同一版代码上生成（代码校验值包含整个程序包，仿真期间改了网页端文件也算改代码；2026-12-23 那一次的例外写在 `home_full_study.py` 的 `SAME_CODE`）。顺序：上面的 `run_home.py` 之后、汇总之前运行

```bash
for stage in single parts steps vllm pieces; do uv run python experiments/batches_in_flight.py $stage --jobs 6; done   # vllm 一步 96 次运行，6 个进程约 3 小时；其余几步合计约半小时
uv run python experiments/batches_in_flight.py check   # 每类重跑一条记录并逐项比较
```

R2、Q4、R5 里几张靠同时多批得到的图另加一句说明，重建这些研究后运行 `uv run python experiments/note_several_batches.py`。

一个请求整个转给别的家、和把模型切分在几家相比，回答要多久（`r6-homes-share`，页面上在问题 R7 下）：只有计算、没有仿真运行，数值取自 theorist 的 `docs/theory/whole_requests.json`；一个请求的几个速度取自主研究的 `results/r6-home/study.json`（所以要先生成主研究）。能服务多少人由下面的 r7 仿真回答，这里不再给出。

```bash
uv run python experiments/homes_share_study.py --no-index   # 写 results/r6-homes-share/study.json；不带 --no-index 时同时重写 results/index.json
```

## 很多家庭互相转发整个请求（r7）

这一研究不由仿真器引擎运行，而是按请求的事件仿真（`homes_sim.py`）：每户是一台服务器，读提示和生成 token 的时间来自引擎运行（`home_times.json`）。请求长度和一天各小时的请求比例取自公开记录 BurstGPT（全部 231 天的平均，含周末），另用 Azure 2024 的一周作对照。

```bash
uv run python experiments/home_times.py                       # 引擎给出的读提示和每步时间（约 1 分钟）
python3 -I experiments/request_traces.py                      # 下载并汇总两份公开记录（只保存计数和长度样本）
nice -n 10 uv run python experiments/homes_full.py --jobs 24  # 全部运行；情形清单写到 homes_cases.json
uv run python experiments/homes_study.py                      # 写 results/r7-homes/study.json
uv run python experiments/homes_runs.py one CASE SEED         # 重做页面上的某一次运行，并与保存的记录比较
uv run pytest -q tests/integration/test_homes_simulation.py
```

每次运行只保存汇总计数（不保存单个请求），在 `runs/studies/r7-homes/records-<代码校验值>/`；决定结果的三个文件（`homes_sim.py`、`home_times.json`、`request_traces.json`）在运行期间不能改。磁盘剩余低于 40 GB 时停止。

### 有几户能从外面连上才够（中转户）

R7 假定任意两户能互相连上。家庭路由器后面常常做不到：两户都连不上时，数据要经第三个能连上的户中转。`homes_sim.py` 的 `reachable`（默认关闭）：前 k 户能从外面连上、同时充当中转；没有任何中转户开机时，没有电脑的人连不上任何一户，有电脑的家庭只能用自己家；最后一个中转户关机时，正在经它回给别家用户的回答中断，只能在用户自己家（开机时）重新开始，否则算没有回答。中转本身不增加时间，也不计中转户的流量。

判定沿用 R7：最忙一小时里至少 95% 的请求回答得够好。注意这个判定看不到夜里的失败（例如所有中转户夜里一起关机），结果里另给全天和各小时的数字。

```bash
nice -n 10 uv run python experiments/homes_helpers.py   # 写 experiments/homes_program/helpers.json（11808 次运行，8 个进程约 5–6 小时；负载高于 50 时等待；已有记录直接复用）
```

### 真实家庭会遇到的问题一起加上

R7 页面最前面的两张图。一个家能承受多少请求（每小时），分四档问题（`homes_all.py` 的 `LEVELS`：温和、常见、忙时开机更少、严重；运行前定好，数值由 theorist 给出，多数是假设），并逐个去掉或只加某一个问题。问题都是 `homes_sim.py` 里默认关闭的选项：掉线要过一会才发现（`notice_s`）、经中转多花时间（`pass_s`）、主人自己在用电脑（`owner`）、发热降速（`speed`）、几户电脑较慢或种类不同（`kinds`）、请求成串到来（`bursts`）、回话丢失（`fail_ask`）。指标的定义写在 `homes_all.py` 开头：上限是最忙一小时里仍有 95% 请求答得够好的最高负载，下限是电费（含开机空闲功耗和那台常开小电脑）不高于最便宜 API 价的最低负载；上限低于下限即这一档不成立。全部是仿真，硬件速度和问题取值没有真实设备校准。

```bash
nice -n 10 uv run python experiments/homes_all.py levels single added remedies groups small   # 78 个情形、23776 次运行，8 个进程约 8 小时；写 experiments/homes_all/<部分>.json；负载高于 50 时等待；已有记录直接复用
nice -n 10 uv run python experiments/homes_all.py --replay-all   # 每个情形、每个负载用当前代码重跑一次并与记录比较，写 homes_all/replay.json
uv run python experiments/homes_study.py                         # 两张图由 homes_all_chart.py 生成，写进 results/r7-homes/study.json
```

记录在 `runs/studies/r7-homes/records-<代码校验值>/all-*.json`。四档的记录在 `f6e1bef0`，其余几部分在 `ee43f5e1`；后者里 1001–1016 这些 seed 的记录是从前者复制来的（由旧代码生成，`homes_all/replay.json` 说明两版代码结果相同），1017–1032 是新代码补跑的。改过 `homes_sim.py` 后重跑第一条命令会按新校验值全部重新仿真；只想确认结果没变，用 `--replay-all`。请求到达的成串程度和忙日取自 BurstGPT：`uv run python -I experiments/request_bursts.py`（下载公开记录，写 experiments/request_bursts.json）。

## 给“互相转发请求的小程序”的预测

`homes_predict.py` 在看到任何实测之前，用 `homes_sim.py`（把它随机产生的请求换成固定清单）预测 sim-engineer 的小程序应该给出什么：十户、每户四台 Mac mini、没有中心名单、随机问 3 户、间隔 2 s 最多问两轮，请求全部来自没有电脑的用户，好回答指首 token 不超过 30 s 且之后每秒不少于 5 个。到达 600 s，只统计 120 s 之后到达的请求。范围来自 200 个“问哪几户”的随机种子。程序若加速运行，所有时间（包括户间时延）要按同一倍数缩短。

| 清单 | 每户每小时请求 | 每户最多同时 | 第 300 s 起 |
|---|---|---|---|
| A | 1000 | 8 | — |
| B | 500 | 8 | — |
| C | 800 | 8 | 3 户关机（连接立刻断开），到结束不回来 |
| D | 与 C 同一批请求 | 8 | 3 户死机或断电（不回话，6 s 后才被放弃；问到它时最多多等 1 s） |
| S | 1270 | 24 | —（压力试验） |

```bash
uv run python experiments/homes_predict.py lists     # 写 experiments/homes_program/run-*.json（固定请求清单）
uv run python experiments/homes_predict.py predict   # 写 experiments/homes_program/predictions-2.json（约 1 分钟）
uv run python experiments/homes_predict.py first     # 重算第一版预测，应与 predictions.json 相同
uv run pytest -q tests/integration/test_homes_predict.py
```

实测（`prototype/homes/measure.py run`，原速，按 A、B、C、D、S 依次）做完后，用 `uv run python experiments/homes_compare.py <含 A/…/S/ 的目录>` 与预测对照，写出 `homes_program/measured.json` 和每个清单的 `measured-<名>.jsonl`。

对照之后，`uv run python experiments/homes_chance.py chance`（约 2 分钟）考虑到同时比较了上百个量、每个清单只跑一次，判断超出范围的量是否超出偶然；`… replay` 让仿真按程序实际问过、发给过的户重放，看差别来自哪里。结果写在 `homes_program/chance.json`、`replay.json`。

之后又跑了 S、第二次 C（目录名 `C2`）和带补救措施的 D（`D2`：不回话的户 30 s 内不再问）。`D2` 的预测另存为 `predictions-4.json`（`… homes_predict.py remedy`；`predictions-3.json` 数字相同，只是规则描述有一处不准）。`… homes_predict.py first` 把各版预测重算一遍，应全部相同。R7 研究里的图“程序对预测”由 `homes_program_chart.py` 生成（`homes_study.py` 调用）。

`predictions-2.json` 是现在有效的预测：按小程序的消息顺序算（问、答、把请求发过去、可能被拒绝、死机要过一阵才发现，即 `homes_sim.py` 里默认关闭的 `one_way_s` 和 `frozen`）。`predictions.json` 是第一版，保留不改：问到即占位、关机立刻发现、3 户一天后回来、没有清单 D。两版在看到任何实测之前写成。
