# Heterosim experiment workbench

The workbench is an English, local, single-user application. It uses the same specification parser, lowerer, simulator, and result exporter as the CLI. It does not change simulation semantics.

## Start from source

Python 3.12+, uv, and Node.js 22.12+ (or Node.js 24) are required for development. Node is only needed to build the frontend.

```sh
uv sync --extra web --locked
npm --prefix frontend ci
npm --prefix frontend run build
uv run --extra web heterosim ui --runs-dir runs --port 8765
```

Open **http://127.0.0.1:8765**. The default listener is loopback. The application loads built frontend assets from the Python package, not a CDN. Fonts are bundled locally. To use additional hardware profiles, pass `--profiles-dir /path/to/profiles`.

For frontend hot reload, keep the Python server running and execute:

```sh
npm --prefix frontend run dev
```

Open the URL printed by Vite. Its `/api` proxy preserves the request host, so same-origin mutation checks work in development. Restart the Python service after changing backend files, or use Uvicorn's factory/reload mode for backend development.

## Study results

The first page answers the research questions from many runs at once. It reads two kinds of files from `experiments/results`, or from the directory named in `HETEROSIM_STUDIES_DIR`:

- `index.json` holds the overall question and answer, one entry per research question (answer, outcome, confidence and why, explanations, evidence, assumptions, limitations) and the glossary. All answers and chart titles come from these files, never from the frontend.
- `devices.json` (optional) describes real products: `sources` by key (`title`, `url`, and a `note` on how far to trust it), `devices` with one entry in `parts` per memory (`memory`, `bandwidth`, `compute`) and further figures such as PCIe in `other`, and `checks`, published measurements beside the simulation of the same setup. `value` is what the simulation used, `nominal` what the maker states. `basis` is `benchmark`, `specification` or `assumed`; the first two need `sources`, and a figure scaled from another device is `assumed` with a `note` that says how. Missing origins are listed at the top of the page. Checks with a `group`, for example "Mixture of experts", are counted and listed apart, after the others. Checks with the same `group` are listed and counted on their own; if the group has the `label` of a question, the certainty of that answer links to it.
- A study of such devices has `"synthetic_hardware": false` and `hardware_basis` with `kind`, `note` and the `devices` it uses. Every question, study and run then says which kind of hardware it rests on; none of them is called measured. The devices of a question stand below its main charts, open for up to five. The checks stand once, under the first question with real products: those with `"used_for_calibration": true` are kept apart and do not count towards the stated error, because the figures were worked out from them. Checks of the same metric and model size form a group, and the range and the worst miss of each group are always in sight; the single rows are folded. "Too fast" always means that the simulation is too optimistic, also for a metric in seconds, and within 5% counts as about right. `checks_note` (optional) is shown below the checks, for how they relate to other tests that the texts mention. Sources are numbered in the order of `sources`.
- A question can open a `group`, which puts a heading over it and the next ones. A glossary term with `questions` is explained in those only, so that "Desktop" does not show assumed figures beside a real product.
- `<study-id>/study.json` holds one study: variables, metrics and their definitions, series, limits, charts, points and predictions. Each point lists its runs with seed, command and `run_dir` relative to `--runs-dir`. A run that is stored there can be opened from the point; otherwise only the seed and command are shown.

`src/distributed_llm_simulation/web/studies.py` defines both formats. The server reads the files on every request and does not repair them. It reports undeclared keys, run counts that do not add up, and published `n`, min, max, p05, p50 or p95 that differ from the listed runs by more than 0.1%. A metric whose key starts with `within_` is a share of all planned runs: its `n` must be `n_runs` and its `mean` the number of finished runs with a value of 1 divided by `n_runs`. The page shows these next to the chart.

Each explanation is `{"text": …, "basis": "simulation" | "calculation"}` in plain words. A calculation has no runs behind it, so the page frames it as "Calculated, not simulated". Explanations are folded under "Why is that?".

How to read the page:

- A dot is the median. A solid bar reaches the 95th percentile (p95); a shaded box is its confidence interval, which runs to the edge of the plot when it has no upper end. A hollow dot has too few runs for a p95, and its dashed bar spans the fastest and slowest run. A point without randomness is one run and has no bar. The bars describe the spread; they do not decide whether a limit is met.
- A random point is judged by the share of its runs that meet every part of the limit at once, for example "97 of 100 runs met both limits". A run that did not finish counts as a miss. The exact binomial 95% interval of that share decides: **Meets** if its lower end is at least 95%, **Misses** if its upper end is below 95%, otherwise **Cannot tell**. 100 of 100 runs meet a limit (lower end 96.4%); 99 of 100 cannot tell (94.6%).
- A metric that is itself a share of the runs (a `mean` with an interval and no `p50`) is drawn as a dot with its confidence interval; with the unit `share` it reads as a percentage, against a dashed line at the 95% of runs that are needed. It is not compared with a baseline, because a multiple of a share says little.
- A series keeps its color wherever its key appears. `"like": "<key>"` gives a series with another key the color of that one, for the same devices in another study or under another condition; inside one chart the two differ by the shape of their points or, for bars, by filled and hollow bars. Different devices only share a color in one chart if it shows more of them than the eight colors, and then differ in the same way; within a question they share one only if it shows more of them than that.
- The line style follows the `role`: a `candidate` is solid, a `baseline` dashed, and a `control` or `reference` dash-dotted. The page explains this as "machines that share one model", "a baseline, which does not share" and "a control or a reference", so a set-up that shares a model must not have the role `baseline`. Two lines of one chart with the same style always have different shapes, so color is never the only difference. The test `frontend/src/looks.test.ts` checks this for every line chart in `experiments/results`. A line chart can hold eight lines of each style.
- The share is recomputed from the listed runs when a limit is edited. If the value of any finished run is missing, the result is "Cannot tell"; p95 is never used instead. A point without randomness compares its single value and shows no share.
- The table under a chart names the metric that limits a series, with "(not in this chart)" if the chart draws another one. It compares the charted metric with one baseline, as in "Faster than 1 desktop alone at all 4 tested points"; the others are folded. That one is `primary_baseline` of the study, the same in all its charts, or the strongest one of each chart if none is named or the chart does not show it. A series can name another one with `"compare_with": "<baseline key>"`, for example two desktops that share against two that work alone. The other metrics that have limits are compared as well, with a warning where they are worse: a short time per token can come with a long wait for the first one. A chart that only has baselines and references has no such column. Where random runs show a p95 next to the median, the two are compared apart and named, "Median: faster …" and "95th percentile: slower …", because one can be ahead where the other is not. A metric whose values have `"n": 0` at a point with runs was calculated from the results, and the tables say that it has no run. The definition of such a metric is written out under "How the calculated values were worked out".
- The bars of a `breakdown` stand in the order of the series; `"sort": "value"` puts the shortest first.
- A chart of kind `breakdown` can name a second time with `"mark": "<metric key>"`, for example a slower time calculated from published results. It is drawn as a tick on each bar with its value in brackets, and in the Time view only. Declare the metric with a `definition`, and summarize it with `"n": 0` if no run gave it. The tables of the study then use it beside the simulated time per token: where the two lead to different results, against a limit or a baseline, they say "cannot tell", and a crossing is given as the range between the two. A range of ratios then says that it covers only the points that are decided.
- A `ranking` chart compares many set-ups in one metric: a horizontal bar for each series, the best at the top by the `better` of the metric, with its value at the end. It takes the fields of a line chart; `where` has to leave one point for each series, and the page reports if it does not. The color gives the `role` of the series, because more than eight devices cannot be told apart by color. A point without any run comes last and says "none within the limits". It shows no spread, so the page reports random points in it.
- A `tradeoff` chart draws one metric against another: `x` (horizontal) and `metric` (vertical) are both keys of metrics, for example speed per user against total speed. `curves` names the variable whose values are the curves, such as the delay; without it, each series is one. Every point is one setting and opens its run. Nothing random may be in it.
  - The line joins the tested settings that no other one on the same curve beats: none is better in one metric and at least as good in the other, with differences below 0.1% ignored. The page works this out from the points. The line goes in steps, because nothing between two settings was simulated; the other points stay small and pale. Curves of a variable are colored in its order, and the direction that is better comes from `better` of both metrics.
  - The table below gives, for each curve and set of limits, the best tested setting, its load and what limits it, also on slower devices. `thresholds` with a `min` on the horizontal metric become upright lines.
  - `limited_by` of a point names one of the `limiters` of the study (`key`, `label`, `definition`), and `limiters_basis` says whether a `simulation` or a `calculation` decided it. The strip under the chart shows it for the settings on the line.
  - `"slow": {"x": …, "metric": …}` names the same two metrics on devices as slow as published runs, with keys that end in `_slow`; a button switches to them. Such a point has `slow_runs`, listed like `runs` but with the `_slow` keys, and `limited_by_slow`. Its `definition` is shown below the chart.
  - Published figures are a series with the role `reference`, with points of `n_runs` 0, no `runs` and `"basis": "published"`. They are named "published, not simulated" and stay the same on slower devices. The first such series is the one the table compares with. Its `definition` stands under the chart and has to say what the figures include and whose speed they give.
  - `reference_lines` take `x` or `y` here, and in every chart a `note` and `sources` (keys in `devices.json`); this kind of chart shows both below it. A price and a cost are different things, so the `label` has to say what is included.
  - Two `predictions` with the same `x`, one for each metric, make one predicted setting; the boundary of these is drawn as a dotted line.
- `reference_lines` of a line chart (or the bars it becomes) marks values that mean something in themselves, such as the 1 of a ratio: `[{"y": 1, "label": "Equally fast", "above": "sharing is faster", "below": "two on their own are faster"}]`. `y` is in the unit of the charted metric and not negative; `above` and `below` are optional and say what each side means. The line is solid, unlike the dashed limits and dotted predictions, lies behind the data, and is always inside the axis, even if all data is on one side. Its text stands beside the line, on a narrow screen only its `label`, on the line itself, and in the description for screen readers. Keep the texts to a few words. Other kinds of chart do not draw it, and the page reports that. A metric with the unit `×` is written as "1.6×".
- Without randomness, a chart over separate cases (a `category` axis) shows bars, because nothing lies between the cases. A point without any run has no bar, and a note says why; if its value is 0, because no load was found within the limits, "none" stands in place of the bar, the tables say "None within the limits", and no multiple is given. In a line chart such a point is hollow, reads "none", and no line leads to it. Where every point was chosen by a limit, so that one of its coordinates is the label of that limit, the columns that check the limits are left out, and so are the rows of the baselines. A `ranking` keeps all rows if its runs record their load, and gives the requests in progress at once over all machines for each bar.
- Confidence is **high** if simulation and independent estimates agree and the speeds that matter were measured on real devices, **medium** if they agree or the difference is explained but the speeds are assumed, and **low** if there are too few runs, an unexplained difference, or only a calculation.
- Differences within 5% read "about the same", in counts as well as ratios, because the inputs are assumed figures.
- The first sentence of a written answer is shown as a headline and the others as a list, so it should carry the conclusion by itself. A number that a chart holds fixed stands above the chart unless the title or `reading` names it.
- The names of the limits ("Interactive", "Tolerable") are explained under the overall answer and wherever an answer or a chart title uses them, with the limits that apply now.
- The overview of a run that belongs to a study gives the values its limits were judged on. If such a value is not the median over the run's batches, for example because the study takes the slowest request, or only the time while every request is being answered, it is the large number, with the name and definition the study gives it. The median over whole answers follows in smaller text and says that it includes the stalls while other prompts are processed. Medians of one run are the usual ones, between the two middle values of an even number; `p50_latency_s` in `summary.json` and the medians of a study over random runs are nearest-rank values, the lower of the two.
- The list of questions at the top shows the first sentence of each answer and leads to the rest, so that sentence has to stand on its own.
- If the page has real products as well, a question that rests on assumed devices only is folded to its question, the first sentence of its answer, outcome and confidence. A button opens it, and so does any link to the question, to a chart in it or to its study.
- Each question opens with its answer and its main evidence: the entries marked `"main": true` in `evidence`, at most two, or the first two charts if none is marked. Everything else is listed by title under "More evidence", which is closed until it is opened or a link leads to a chart in it. A chart that serves several questions is drawn once, under the first one that marks it as main or else the first that lists it; the others link to it. `/#figure-<study>-<chart>` leads to a chart and opens it; `/#study-<study>` leads to the main chart of a study.
- Over a numeric axis the table under a chart says up to or from where the limits hold. "Up to about 150 ms" is interpolated on a straight line between two neighboring tested points and rounded to two digits; it is neither simulated nor taken from a formula. It is given only without randomness and for a variable with a unit. If a line on logarithmic axes differs by more than 10%, both readings are given as a range, "Up to about 40 to 45 ms"; if they are more than a factor of two apart, the text says "Up to a point between 1 ms and 1,000 ms". With randomness, or for numbers of requests, it names the two points, "Up to 5 s, not at 20 s". The same holds for where a series falls behind a baseline: there the lines of the two meet, as the baseline can change along the axis too. Where the limits do not hold in a single range, the table counts tested points. Numbers of requests are never interpolated. If all points of a series name the same `run_dir`, the table says yes or no and that it does not depend on the variable, and the page of that run does not name the variable.
- A request is what one user sends. The engine treats a batch as one request, so every page counts "1 batch of 2 requests" and gives the output tokens of each request. A row or filter for one engine request with the identifier `request0` is called "Batch 0 (9 requests)"; the identifier itself stays in the trace and the files. Its token count is that of the whole batch, with the count of each request below it.
- Runs that record `batch_size` and `requests_in_flight` (the number of batches in progress) show the load they served, for example "3 batches of 11 requests", in the tooltip, the value table and the details of a point. With `devices_apart` above 1 the load is that of each machine. Such a run simulates one of several equal machines that work apart, and its page, its entry in the list and its column in a comparison say so.
- Percentiles may rank runs that did not finish as the slowest. The number of such runs is shown at the point.
- A series that does not depend on the horizontal variable is a flat line, unless its role is `control`: a control has a fixed setup of its own, so it is a single point at "Fixed", left of the axis. Dotted lines are predictions; a dotted ring is the prediction for a single point. A note names lines that lie within about two pixels of each other everywhere.
- The limits can be edited on the page. Charts, tables and the sentence that names the limits above each chart follow, so `reading` should not repeat them; sentences in it that name a limit are dropped. The written answers keep referring to the original limits and are marked where a question rests on a changed one, and so do shares (`within_<limit id>`) and points chosen by a limit; the page says so. An empty or invalid field keeps the last valid limit.
- Studies marked `example` or `pilot` carry a banner; example charts also have a watermark.

To develop without research data, generate the example study. It simulates a toy model (the values of `example-tradeoff` are made up by a formula, without runs), takes a few minutes, and is never loaded by default:

```sh
uv run python frontend/example-study/generate.py --output /tmp/heterosim-example
HETEROSIM_STUDIES_DIR=/tmp/heterosim-example/results \
  uv run --extra web heterosim ui --runs-dir /tmp/heterosim-example/runs --port 8772
```

## Appearance

Use the **Light theme / Dark theme** button in the header. Dark is the default; the browser remembers an explicit selection across page navigation and refresh. Theme changes also update React Flow, chart colors and the source editor without changing the experiment draft. Graph selection and viewport position are preserved.

DAGs use brighter, thicker edges and matching arrowheads, opaque high-contrast edge labels, distinct tensor/memory/transfer nodes, and a visible selection outline. Node labels wrap to two lines, and initial fitting avoids shrinking large graphs below a readable scale. Use **Readable view** to focus on the start of a large graph, **Fit all** for an overview, or pan and navigate with the minimap and zoom controls.

## Terms and run list

Underlined terms explain themselves on hover or keyboard focus; the texts are in `frontend/src/terms.ts`. **Runs** groups the runs of one study or sweep, collapsed, and shows time to first token and time per output token for each run.

## Workflow

1. **New experiment**: choose a workload and compatible hardware profile. Scenario fields regenerate specs only when you click **Build scenario**. Rebuilding asks before replacing manual edits. Until then a badge says that a run would still use the previous ones. The default templates use the same known-compatible device IDs as the CLI demos.
2. **Configure**: change resource capacities, channel bandwidth/setup/latency, scheduler, transfer model, seed, and run limits. Exact byte counts and supported unit strings are parsed by Python. The placement table supports operator filters, bulk device assignments, and explicit kernel selection.
3. **Advanced sources**: edit any of the four source documents as YAML or JSON. Import/export an experiment bundle, or load a file into the selected document. The bundle stores source text, retaining integers beyond JavaScript's exact range. Validate advanced edits before trusting the form or graph preview.
4. **Run**: a validated snapshot is submitted to one isolated worker. Additional jobs queue. The task list shows live job states; it does not claim to stream simulator progress. Completed artifacts unlock result charts.
5. **Read the result**: a run opens with time to first token, time per output token, the limits of its study if it belongs to one, and where the time went. The time breakdown is the main explanation; each instant counts once, as computing, moving data, waiting for a fixed delay, or idle. In a run whose links lose all bandwidth for a time, "Waiting for a link that is down" is a part of its own, read from `environment_trace.jsonl` and the links of each transfer in `execution.json`; without those files the label says that the two are not told apart. A run opened from a chart leads back to that chart. The critical path is one possible explanation of the schedule, collapsed by default and an optional underline in the timeline. A run that did not finish opens with one sentence saying why; the raw state is collapsed below it. Assumptions are given in plain words, with the stored wording collapsed below. Graphs, trace and configuration are marked as being for checking details. A run of a study also names its model, from the entry of `fixed` labelled "Model" and its `note`: the files of a run hold operators, not the settings of the model.
6. **Explore**: inspect physical topology, logical/execution DAGs, startup/body timelines, resource curves, trace events, scoped bounds, model assumptions, and LLM metrics. The hardware topology draws one box per host and one line per pair of hosts, labelled with speed and one-way delay; dashed lines were not used by the run. Graphs show up to 400 matching nodes; filter large graphs. Resources are drawn as one strip each, on its own scale, because links between hosts are far slower than memory; select one resource for a larger curve. Resources that were never used are listed below the strips. Timeline filtering and zoom are independent of the replay cursor. Playback replays recorded simulation time. In the timeline, Start and End also set the time that the axis covers, and a run with a single request offers "Show only the second token". Steps narrower than two pixels are drawn wider, and a note says so.
7. **Compare**: select two to four runs and a baseline. Every result says whether it is better or worse and by how much. What was set up differently is listed in words; exact input hashes are collapsed. The load is the number and batching of the requests, prompt and output length and the size of the model; runs with different loads are marked, and nothing is called better or worse between them. Moved data is split into what went between hosts and what was copied inside one, read from the channels in `resources.csv`; if these do not add up to the stored total, only the total is shown. A pool with the same name in two different profiles is not necessarily equivalent hardware.

Transformer template fields include TP stage/rank devices, pool mappings, model dimensions, prefill/decode sizes, microbatches, and an optional offload pool. For two-host TP use the `two_hosts` profile with stages `[["gpu0", "gpu1"]]` and pools `[["hbm0", "hbm1"]]`. For two-stage PP use `[["gpu0"], ["gpu1"]]` and `[["hbm0"], ["hbm1"]]`. The core validates divisibility, kernel support and routes.

## Storage and task lifecycle

Every new run gets an independent `ui-<job-id>` directory inside `--runs-dir`. Existing runs, including nested CLI sweep/oracle results, remain read-only. The catalog discovers `summary.json`, `manifest.json`, and `invalid.json`; missing optional files do not prevent browsing the overview. Inputs reconstruct graphs without requiring graph exports.

Queue metadata and submitted drafts are stored in `<runs-dir>/.ui/jobs/`. There is one active worker. Cancelled queued jobs never launch. A running cancellation sends terminate, waits up to five seconds, then kills if necessary. Shutdown terminates active workers; queued/running jobs become interrupted after restart and never restart automatically. Failed/cancelled/interrupted job configurations can be copied into a new draft. Cancelling cannot create a complete trace if the simulator had not exported one yet; partial files are retained.

Job states (`queued`, `running`, `finished`, `failed`, `cancelled`, `interrupted`) are separate from simulation outcomes (`SUCCESS`, `NO_PROGRESS`, `TRUNCATED`). A `finished` job can therefore contain an infeasible simulation with an auditable failure snapshot.

## Curve interpretation and limits

- A rate resource with `policy: fifo` in the hardware profile sends one transfer at a time, also with the `fluid` network mode. The overview then names these links ("one transfer at a time on the upload links; others share the bandwidth"). In the timeline the bar of a transfer includes the wait for its turn, with a rate of zero; this is not a dropped link, and the time split counts it as moving data because another transfer is using the link.
- Memory is reconstructed from aligned ALLOCATED/FREED events by allocation ID and canonical physical pool. Shared UMA views do not add capacity. Persistent weights, outputs, and KV may remain resident at run end.
- Service rates combine RATE_CHANGED/ACTIVITY_FINISHED events with execution demand coefficients. Fixed-kernel declared IO is included as normalized service; unmodeled physical IO is not inferred. Dashed lines show capacity, while the CSV table separately reports slot/gate reservations.
- Requests for a time window preserve the immediately preceding value. Downsampling retains the first, lowest, highest and last point of equal time slices, so instantaneous peaks stay visible and a curve is inexact only within one slice (1/500 of the window by default). Summary metrics are never computed from downsampled curves.
- A summary-only trace cannot reconstruct memory/rate curves. Activity-only traces lack dynamic rate changes. The UI labels unavailable curves rather than inventing zeros or extrapolating from aggregate utilization. Legacy runs missing required inputs or artifacts show a diagnostic.
- Raw trace pages contain at most 1,000 matching events per request (100 per UI page). Derived curves are lazily reconstructed from the saved trace and cached for up to eight runs; the first query still scans the source trace. Graph and timeline payloads are intended for prototype-scale workloads, not unbounded distributed telemetry.
- The frontend does not add fluid compute, live engine streaming, topology creation by dragging, authentication, collaborative editing, or launch controls for sweeps and oracles. Use the CLI for search and load the resulting run directories for analysis, or summarize them as a study.

## Verification and packaging

```sh
uv run --extra web pytest -q
uv run --extra web ruff check src tests examples
uv run --extra web ruff format --check src tests examples
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
# With the local server running:
cd frontend
npx playwright install chromium
npm run test:e2e   # HETEROSIM_URL selects a server other than port 8765
```

`e2e/results.spec.ts` needs a server on the example study and is skipped otherwise. Playwright exercises real execution, duplicate/import state, graph selection, trace filters, result comparison, Transformer token metrics, OOM diagnostics, worker cancellation and narrow-screen layout. It creates named browser-test runs in the server's results directory. Use a separate `--runs-dir` for acceptance testing. Screenshots and Playwright failure traces are test outputs; no experiment data is uploaded.

Build the frontend **before** `uv build`. The frontend build copies the canonical repository hardware profiles into package data; generated static/data folders are ignored by Git but included in wheel/sdist as Python package data. Release builds therefore contain both the UI and demo profiles. A packaged installation needs the `web` extra and no Node runtime:

```sh
uv pip install 'distributed_llm_simulation-0.1.0-py3-none-any.whl[web]'
heterosim ui --runs-dir ./runs
```

Without compiled assets, `heterosim ui` exposes an actionable build instruction instead of a blank page. Backend OpenAPI documentation is available at `/docs`; the typed contracts are versioned separately from core simulation specs. File access is limited to discovered run IDs and a fixed artifact allowlist inside the configured root; cross-origin mutations are rejected.
