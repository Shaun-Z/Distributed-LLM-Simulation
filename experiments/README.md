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

已提交的 r2 结果分两段跑成，代码版本相同（a8eefa7 的干净副本）：第一段的进程在后台任务的 2 小时上限处停止（完成 71/489），第二段复用这 71 个已完成运行（记录从它们保存的 `manifest.json`、`summary.json`、`requests.csv` 组装，逐个核对过源码哈希；抽查 5 个重新仿真，逐字段一致）并跑完其余。之后只用 `--reaggregate` 按当前定义重新汇总，不重跑仿真。完整重跑 `r2-many-requests` 和 `r2-bus-speed` 约需 3 小时（12 进程；64 核机器上另有约 90 的负载时，单卡桌面机输出 256 的运行每个约 25–35 分钟），超过 2 小时上限，请放在不受限的终端里跑，或分批。
