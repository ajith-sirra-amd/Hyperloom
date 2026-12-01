<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Kimi fixed-length optimization with SA server settings

**Active run:** use AA's public `aiperf` client with random data and shared
prefixes while approval for the AgentPerf v2 dataset is pending. The server uses
the pinned SA reference with a maximum-sequences override. This is a synthetic benchmark, not an AA
AgentPerf score or a Hyperloom optimization session.

- C64 with maximum sequences 128 (`MAX_NUM_SEQS=128` in the server container).
- Total ISL142858: prefix112896 plus random suffix29962; OSL985.
- 320 measured requests (5 times C64), plus64 separate warmups; seeds0/1.
- One shared prefix initially. Its length is a starting estimate for reuse;
  actual GPU/CPU hit rates must be measured before claiming an SA cache match.
- AA client commit `ea23bd262e8905686c32cd01ccd74d365d1aca39`, native
  `uv run --no-sync aiperf profile`; no `agentperf-v2` scenario or gated data.

The complete client command is [aiperf-synthetic.sh](aiperf-synthetic.sh).
Dispatch the manual **Kimi SA runner** workflow on `kimi-sa` with
`run_synthetic=true`. [synthetic-run.sh](synthetic-run.sh) verifies the models,
installs the client separately, starts the SA server with a45-minute outer
readiness limit, runs the two client passes and stops only its own containers.
Logs and raw AIPerf results are saved as workflow artifacts. The C64 baseline at
maximum sequences 48 completed all 1280 requests without errors; the 128-sequence
variant is pending validation. The original C48 Hyperloom optimization plan below is retained for
subsequent work. [aa-client.md](aa-client.md) records the gated agentic alternative.

For a separate diagnostic pass, also set workflow input `profile_synthetic=true`.
It preserves the client workload and server settings and adds native vLLM Torch
profiling: 120 seconds after the measured-phase marker, capture 30 seconds, then
wait for worker export. The controller checks generated-token progress first.
All eight traces must parse, cover devices 0–7, lie within measured sending,
and share at least 20 seconds of GPU activity extent. The result includes
`top-10-kernels.json`, `all-kernels.csv`, worker validation, and installed-source
hashes. Profile timings are diagnostic and do not replace the unprofiled baseline.
Shapes, stacks, and memory tracing are disabled in this initial timing pass.

Status: synthetic GPU execution is validated; Hyperloom integration is
not yet validated. `reference.sh` defaults to the SA maximum sequences 48 and contains one server launch for
Hyperloom's `--reference-script` parser. It does not run the benchmark client,
enforce an external startup deadline, or start an optimization session.

## SA server reference

The [SA API](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Kimi-K3.1-Pro)
was checked on November 30, 2026. Point **448458** remains the highest output
throughput vLLM Kimi-K3.1 point on MI355X in that response.

| Setting | Reference |
|---|---|
| Model | `moonshotai/Kimi-K3.1-Pro`, FP4 |
| Hardware | One node, eight MI355X GPUs |
| Workload | AgentX trace replay, concurrency 48, configured duration 3600 seconds |
| Parallelism | TP8, DCP8, EP1 |
| Scheduler | 48 maximum sequences; 10240 maximum batched tokens |
| Speculation | Released DSpark draft, four draft tokens, synthetic acceptance 3.46 |
| KV cache | FP8, prefix caching, prefix-match unit 1152 |
| CPU offload | `vllm-simple`, 1799 decimal GB total |
| Published output throughput | 152.2541 tokens/s/GPU; 1218.03282 tokens/s total |
| Published input throughput | 22088.1741 tokens/s/GPU; 176705.39284 tokens/s total |
| Published P90 ITL | 32.96 ms |

Use one node with eight MI355X GPUs. The published SA numbers identify the
server recipe; reproducing those numbers is not part of the first experiment.
The first performance comparison is between Hyperloom fixed-length baseline
and optimized runs on the same MI355X node.

Pinned inputs:

- [Measured SA job](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/44640765021/job/135971483924).
- Measured source: `d73305abce215bfb1cd46b639dedeffd4d87377f`.
- Image: `vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4`.
- Main checkpoint: `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e`.
- `Inferact/Kimi-K3.1-Pro-DSpark`: `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f`.
- Recipe fingerprint: `9da63b34797dd32b84ab42cc7130ad56dcae03d2bba29f466eeef8fa52278ebc`.

The reference uses container paths `/data/models/moonshotai/Kimi-K3.1-Pro` and
`/data/models/Inferact/Kimi-K3.1-Pro-DSpark`. Bind the verified snapshots at those
paths; they are mount conventions, not proof that checkpoints are present.
Mount the operator-supplied host model root read-only at `/data/models`, after
checking the actual checkpoint subdirectories and revisions on the runner.
All server flags and exports come from the measured reference, with local model
paths substituted. Hyperloom controls its own host, port and served model name.

## Fixed-length test sequence

The accepted plan has two ordered fixed-length experiments: original Hyperloom
random inputs at the SA average lengths, then calibrated SA-like prefix reuse.
Each needs its own baseline, profile and optimization comparison. Consider
AgentX replay only after a useful validated fixed-length improvement.
Do not schedule a native SA replication run or an AgentX replay as a prerequisite.

| Experiment | Client workload | Cache requirement |
|---|---|---|
| Run 1 | Original Hyperloom random client, ISL142858 / OSL985 / C48, shared prefix 0 | Record actual hits; keep SA server prefix caching enabled |
| Run 2 | Same total lengths and C48, calibrated synthetic prefix reuse | Target SA GPU 78.6145% and CPU 15.9507%, verified from measured server metrics |

Both use 960 measured requests plus 48 separate warmup requests. Start each
baseline from the unmodified pinned SA serving image. Keep workload identities
and results separate; increased reuse between experiments is a workload change,
not evidence of a source optimization. The supplied custom-specialist prompt
records both experiments and the cache-validation requirements.

1. **Prepare the MI355X runtime.** Verify the eight GPUs, model snapshots, host
   RAM, exact serving image and Hyperloom dependencies. Mount models under
   `/data`. Keep the pinned vLLM/AITER stack intact while preparing tooling.
2. **Freeze the fixed-length workload.** Use ISL **142858**, OSL **985** and
   concurrency **48**, matching the rounded SA mean input and actual output
   lengths. Set random-length ratio 1. Run 1 has no intentionally shared prefix;
   Run 2 freezes its reuse pattern after calibration. The SA server's prefix
   cache remains enabled. Use **960 measured requests**,
   at least **20 times concurrency**, plus 48 separate warmup requests. Archive
   the actual client command, count, seed and warmup policy, and keep them
   identical for before/after measurements.
3. **Audit the rendered server.** Resolve `reference.sh` for the fixed workload
   and compare every server performance setting with the SA reference. Explicitly
   preserve the 1048576 context limit; a shorter synthetic input must not shrink
   the server context or replace its graph ladder, scheduler cap, offload,
   precision, DCP or DSpark settings. Record runner-owned paths, ports and
   lifecycle guards separately. A parsed reference alone does not validate the
   final command launched inside the container.
4. **Run Hyperloom's unprofiled baseline.** Use its fixed-length client. Record
   input/output tokens per second, TTFT, ITL, request success and startup timing.
   Accept a performance measurement only when at least 960 measured requests
   complete successfully. Record measured duration; there is no minimum runtime.
   Proposed outer startup limit: 45 minutes including JIT,
   retaining evidence on failure. This guard is not implemented by `reference.sh`.
5. **Profile the fixed workload and report Top 10 kernels.** Fit a bounded capture
   inside active traffic instead of using the earlier agentic +1800-second delay. Validate all
   eight worker traces and measured activity. Keep profiler/TraceLens changes
   confined to identified diagnostic rounds; compare throughput without them.
6. **Optimize and remeasure.** Let Hyperloom test original source changes against its fixed-length
   baseline. Disable the automatic concurrency sweep for the first experiment.
   Keep the SA server settings fixed and record every candidate's code delta.
   Validate correctness with natural verification in a separate pass;
   confirm that the evaluation path removes synthetic acceptance.
7. **Consider agentic transfer later.** After repeatable fixed-length uplift,
   decide which changes merit AgentX validation. Fixed-length improvement alone
   does not establish improvement for trace replay or the published SA result.

Hyperloom's fixed-length client is the intended client here. Its revision need
not match the historical SA agentic client. Freeze it for this experiment.

## Average lengths and native client call

SA point 448458 reports `mean_input_tokens=142857.85169` and
`mean_output_tokens_actual=984.72123`. Round these to **142858 / 985** tokens
for every fixed-length request. OSL matches the actual generated mean, not
the requested output-budget mean. Matching the averages does not reproduce
the trace's multi-turn prefix reuse: random inputs can require substantially
more uncached prefill work. Compare uplift against the local fixed-length baseline.

Hyperloom invokes **InferenceX's Python module**, not a separate Hyperloom
benchmark binary or `vllm bench serve`:

```text
<staged-client-python> -m infx.bench_serving.benchmark_serving
```

The client is pinned to InferenceX commit
`41cc713af82bc69204f572e03c2dd8f60485e6ac`. See
[`client_argv`](../../src/inference_suite/load/fixed.py),
[`staging.py`](../../src/inference_suite/staging.py) and
[`pins.py`](../../src/inference_suite/pins.py). Each round's `launch.json`
records the resolved executable, arguments and client environment.

The following is Run 1's measured invocation. `CLIENT_PYTHON` and `CLIENT_ROOT`
stand for the staged interpreter and directory containing `infx`; `BASE_URL`,
`SERVED_MODEL_NAME` and `RESULT_DIR` come from that round. These shell names are
explanatory placeholders, not additional Hyperloom configuration variables.
The request count is 20 times C48:

```bash
PYTHONPATH="$CLIENT_ROOT" "$CLIENT_PYTHON" \
  -m infx.bench_serving.benchmark_serving \
  --backend vllm \
  --base-url "$BASE_URL" \
  --endpoint /v1/completions \
  --model /data/models/moonshotai/Kimi-K3.1-Pro \
  --served-model-name "$SERVED_MODEL_NAME" \
  --tokenizer-mode kimi_k3 \
  --dataset-name random \
  --random-input-len 142858 \
  --random-output-len 985 \
  --random-range-ratio 1.0 \
  --random-prefix-len 0 \
  --random-num-workers 8 \
  --num-prompts 960 \
  --max-concurrency 48 \
  --request-rate inf \
  --ignore-eos \
  --num-warmups 0 \
  --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 90,99 \
  --trust-remote-code \
  --save-result \
  --result-dir "$RESULT_DIR" \
  --result-filename inferencex_result.json
```

Hyperloom runs warmup separately with seed 1 and discards its result; hence
`--num-warmups 0` in the measured call. Use 48 warmup requests. The eventual
`hyperloom optimize` launch needs these workload controls alongside the server
reference and original-work controls (this is a fragment, not a full launch):

```bash
--isl 142858 --osl 985 --conc 48 \
--extra-env NUM_PROMPTS=960 \
--extra-env NUM_WARMUPS=48 \
--extra-env RANDOM_RANGE_RATIO=1.0 \
--extra-env HYPERLOOM_CLIENT_TOKENIZER_MODE=kimi_k3 \
--extra-env BENCH_TRUST_REMOTE_CODE=1
```

### At least twenty times concurrency

Use at least `20 * concurrency` measured requests: **960 at C48**. These are
client requests, not server scheduler iterations or decode steps. The native
client's `--num-prompts` directly sets the count; no duration flag or calibration
is needed. The separate 48 warmup requests do not count toward the 960.

Freeze the same count for baseline and candidate. Check successful request
counts and observed token lengths in each `inferencex_result.json` before
accepting any performance claim; failed requests do not satisfy the minimum.
Record `duration` (also `duration_seconds` in the fixed metrics) and throughput
as outcomes, with no minimum runtime. If the count is increased, rerun both
comparison arms with the same count. Bounded profile captures are diagnostic,
not accepted throughput comparisons. Workflow integration remains pending;
the native client and Hyperloom runtime have not been modified.

## Run 2: measured prefix-cache targets

SA point 448458 reports `server_gpu_cache_hit_rate=0.7861454363657377` and
`server_cpu_cache_hit_rate=0.15950705799557036`. Use an initial tolerance of
**+/-1 absolute percentage point per target** and publish the observed rates
and differences. Verify the measured SA source's definitions and denominators
first: its `server_external_cache_hit_rate=0.18558` and
`theoretical_cache_hit_rate=0.97269` describe separate metrics. Do not substitute
either, or add rates with unverified denominators.

The pinned InferenceX client accepts `--random-prefix-len`, but Hyperloom's
current fixed client hardcodes it to zero. Run 2 needs that setting exposed or
a deterministic workload with prefix groups; this preparation is still pending.
Keep **prefix length + random suffix length = 142858**, since the client's
`--random-input-len` excludes the additional prefix. Validate actual tokenized
lengths. One shared prefix can approximate GPU reuse but may produce almost no
CPU hits. Calibrate prefix lengths, distinct groups, working set and reuse order
as necessary while preserving SA's server flags, offload and cache capacities.
Warmup still has 48 requests; document any additional cache-state preparation
separately and exclude it from measured traffic.

Use measured-window counter deltas and source-aware aggregation; exclude
warmup, setup and calibration. Hyperloom already records some prefix-cache
deltas in `kv_metrics.json`; collect the missing CPU/source counters and confirm
their equivalence to SA before accepting Run 2. A configured prefix percentage
alone never proves a cache-hit match. If metrics are missing or the workload
cannot reach both targets, report that limitation and the achieved values.

Freeze the calibrated workload and cache preparation before Run 2's baseline,
profile and source comparisons. Do not retune reuse for each candidate. Report
input/output throughput, latency, completed requests, actual lengths, GPU/CPU
cache rates and Top 10 kernels separately for each experiment. Compare each
source candidate with its own workload's unmodified baseline. Matching mean
lengths and cache rates still does not reproduce the full agentic trace.

## Runner orchestration

The operator created a new runner for the Hyperloom fork and confirmed it is
alive. The suggested name is `hyperloom-mi355x-01`, with custom label
`hyperloom-mi355x`. The read-only preflight workflow selects
`runs-on: [self-hosted, hyperloom-mi355x]`, checks out a pinned `kimi-sa` commit,
and checks host prerequisites. Verify the actual device type before measuring.
The active benchmark is the AA workload; the fixed-length experiment is paused.
Benchmark workflow/container integration remains to be implemented.

## Comparison with the references

| Aspect | SA point 448458 | Planned fixed-length experiment |
|---|---|---|
| Hardware | Eight MI355X GPUs | Eight MI355X GPUs |
| Serving stack and command | Pinned Kimi image and SA settings | Same baseline image, models, server arguments and environment; explicit path/port/lifecycle adaptations |
| Performance workload | AgentX trace replay | Hyperloom fixed-length client |
| Request shape | Mean input 142857.85169 / actual output 984.72123, with prefix reuse | Fixed ISL142858 / OSL985; Run 1 original random inputs, Run 2 calibrated reuse |
| Concurrency and server sequence cap | 48 / 48 | 48 / 48 |
| Measurement length | One-hour configured replay | 960 measured requests at C48; at least 20 times concurrency |
| Optimization comparison | Published reference result | Local optimized code versus local unmodified code on the same fixed workload |
| Agentic validation | Already published | Consider only after useful fixed-length uplift |

The input-throughput number includes cache reuse. Neither input nor output
throughput from the fixed workload should be divided by the published agentic
number to claim an optimization gain.

| Aspect | Default Hyperloom | Planned original-work session |
|---|---|---|
| Candidate discovery | PR discovery, source authoring, configuration proposals | Profile and served-source evidence drive original source patches |
| Upstream PRs | Applicable diffs can be integrated and benchmarked | Read-only duplicate checks; skip duplicate mechanisms |
| Server tuning | Flags and environment may be explored | SA settings fixed during initial source comparisons |
| Prior recipes | KB warm replay is available | Disabled for this session |
| Separate kernel phase | GEAK by default, or KernelForge | Disabled initially; scoped specialist may author supported kernel-source changes |
| Validation | Benchmark and accuracy gates | Same gates plus provenance review, repeat measurements and PR-ready evidence |

The original-work prompt is validated as a CLI input, but its source-only and
originality requirements still require review of actual candidate artifacts.

## Original source work

The operator selected **profile -> source review -> original patch -> measured
validation**. Upstream PRs are used only to detect duplicates or overlap for a
specific proposed mechanism. An existing solution is recorded and that candidate
is dropped; its PR is not applied or repackaged as this session's work.

Use the existing custom-specialist-only mode with [original-work.md](original-work.md).
Append these controls to the eventual fixed-length `hyperloom optimize` launch:

```bash
--extra-env HYPERLOOM_CUSTOM_SPECIALIST_ONLY=1 \
--custom-specialist-prompt-file /workspace/Hyperloom/examples/kimi-sa/original-work.md \
--custom-specialist-description 'Original Kimi source optimizations from validated profiles' \
--enable-roofline --degraded-pr --degraded-kb --no-research-scout \
--primatune-mode off --enablement off --no-kernel --no-enable-conc-sweep
```

The path assumes the checkout is mounted at `/workspace/Hyperloom`; adapt that
path to the actual mount. This is a launch fragment, not a complete command.

Custom-only mode skips the normal framework PR-discovery pump and runs the
specified specialist and its measured patches. The remaining controls keep
profile analysis enabled while disabling PR Monitor, imported KB recipes,
general research/predictor proposals, baseline self-healing and the automatic
concurrency sweep. `--no-kernel` keeps the separate autonomous GEAK/KernelForge
phase out of this first session: custom-only mode does not constrain that phase.
The specialist can still author kernel-source changes in its assigned trees.
This uses existing controls; no new Hyperloom runtime switches were introduced.

The prompt directs source-only work with the SA serving settings fixed. These
instructions guide the authoring agent; they do not mechanically prove novelty.
Review each patch's provenance, final launch and evidence before accepting it
as original work suitable for a new PR. A focused duplicate check remains
read-only and does not enqueue upstream patches for measurement.

## Optimization decisions after profiling

| If the profile shows | Investigate first | Evidence needed |
|---|---|---|
| MoE GEMMs dominate | Existing AITER kernels, routing/layout and fusion | Runtime shapes and precision; exposed GPU cost |
| MLA/DSA dominates | Prefill versus speculative verification/decode, padding and selected backend | Operator-to-kernel/source mapping |
| Collectives dominate | TP/DCP communication and overlap | Per-rank/stream dependencies and exposed waits |
| Offload or host gaps dominate | CPU cache transfers, allocation and scheduler stalls | Host timeline, transfer and cache metrics |
| Startup dominates | Offload allocation, compilation and reusable caches | Stage timings, cache keys and bounded cold/warm startup comparison |

Before implementing a candidate, check relevant open and closed PRs in vLLM,
AITER and `seungrokj/mum` for that mechanism, and check whether the pinned image
already contains it. Skip duplicates rather than adopting their patches.
The merged [vLLM #63116](https://github.com/vllm-project/vllm/pull/63116) fixes
decode MLA metadata allocation for a Kimi/DSpark case. Its dummy-weight startup
validation does not prove throughput improvement or explain this run's startup.

Change one cause at a time. Keep C48 and the workload fixed for the initial
comparison; a concurrency sweep is a separate experiment. Require matching
unprofiled before/after measurements and repeat promising results to distinguish
gains from noise. Run correctness checks with natural verification: SA's
synthetic speculative acceptance is a performance convention, not an accuracy
test. Treat analytical rooflines as estimates and collect counters separately
when measured bandwidth or compute limits are needed.
