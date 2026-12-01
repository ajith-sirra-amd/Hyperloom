<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Kimi fixed-length optimization with SA server settings

**Active run:** use AA's public `aiperf` client with random data and shared
prefixes while approval for the AgentPerf v2 dataset is pending. The server uses
the pinned SA reference with a maximum-sequences override. This is a synthetic benchmark, not an AA
AgentPerf score or a Hyperloom optimization session.

- C64 with maximum sequences 72 (`MAX_NUM_SEQS=72` in the server container).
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
server completed warmup, but its client exited137 during measured dataset
preparation. No measured result exists for that attempt. The next baseline
and matched profile use maximum sequences72. Continue into matched profiling and original source optimization once the
current baseline is validated. [aa-client.md](aa-client.md) records the gated agentic alternative.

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
The parser reads static text and does not expand shell variables. Before an
optimizer launch, materialize the approved sequence limit into a run-specific
copy and pass that copy as `--reference-script`:

```bash
sed 's/"${MAX_NUM_SEQS:-48}"/72/' examples/kimi-sa/reference.sh > "$RUNNER_TEMP/kimi-reference.sh"
```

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
The first performance comparison is between matched local fixed-length baseline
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

## Current measurement and optimization sequence

Continue the C64, maximum-sequences72, 320-request synthetic experiment above.
The earlier C48/960-request and two-workload plan has been superseded. Keep the
same native AA executable, fixed lengths, prefix, seeds and warmup for the
baseline, diagnostic profile and every source candidate.

1. Validate all320 measured requests and64 warmups, actual token lengths,
   input/output throughput, latency and cache-counter deltas.
2. Capture the matched native worker profile. Validate all eight worker traces,
   then map expensive kernels to the source imported by the pinned image.
3. Run Hyperloom with the frozen workload and original-work specialist. Preserve
   all SA serving settings except the approved maximum-sequences72 override.
4. Require source correctness checks and a separate natural-acceptance accuracy
   pass before accepting an optimization. Synthetic acceptance is not accuracy.
5. Compare unprofiled results with the local baseline and repeat promising
   candidates. Consider real agentic replay after a useful validated improvement.

The complete native client command is [aiperf-synthetic.sh](aiperf-synthetic.sh).
The corresponding Hyperloom point is [benchmark.yaml](benchmark.yaml); its
`/aa/.venv/bin/aiperf` must be staged at the pinned client revision before use.
The optimizer CLI accepts it through `--benchmark-config`. This is prepared
configuration; runner installation and the full optimization session remain
unvalidated.
`--isl 29962` is the random suffix; `--prefix-prompt-length 112896` makes total
input142858. `--request-count 320` sets measured requests, and the independent
warmup call sends64 with seed1. A prefix length does not set the actual cache-hit
percentage: report GPU/CPU counter deltas over measured traffic.

The `hyperloom-mi355x` runner hosts the manual workflow. Profile and optimization
measurements must run exclusively on its eight MI355X GPUs. Prepare subsequent
steps during the active run and continue automatically after validating results.
Model snapshots are mounted read-only at the `/data/models` paths above.

| Aspect | Published SA reference | Current local experiment |
|---|---|---|
| Hardware | Eight MI355X GPUs | Eight MI355X GPUs |
| Serving stack | Pinned Kimi SA image | Same image and reference settings |
| Workload | AgentX trace replay | AA native AIPerf, random fixed inputs with one prefix |
| Input/output lengths | Means142857.85 /984.72 | Fixed142858 /985 |
| Client concurrency / server sequence cap | 48 /48 | 64 /72 |
| Measured requests | Duration-based replay | 320 plus64 separate warmups |
| Acceptance | Synthetic3.46 | Synthetic3.46 for perf; natural verification for accuracy |
| Valid optimization comparison | Published reference | Local candidate versus matched local baseline |

Published AA and SA numbers remain reference comparisons. Different requests,
cache reuse and speculative acceptance prevent a matched-workload uplift claim.

## Original source work

The operator selected **profile -> source review -> original patch -> measured
validation**. Upstream PRs are checked for overlap and prerequisites after a
concrete proposal is formed. Existing PR work may be used when it is a necessary
dependency for a distinct new optimization. Credit its authors and pin its
commit; keep the dependency and original patch separate. A duplicated mechanism
does not become this session's original contribution.

Use the existing custom-specialist-only mode with [original-work.md](original-work.md).
Append these controls to the eventual fixed-length `hyperloom optimize` launch:

```bash
--extra-env HYPERLOOM_CUSTOM_SPECIALIST_ONLY=1 \
--custom-specialist-prompt-file /workspace/Hyperloom/examples/kimi-sa/original-work.md \
--custom-specialist-description 'Original vLLM and AITER kernel optimizations from validated Kimi profiles' \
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
The custom specialist's primary task is to author original GPU kernel changes
in its assigned vLLM/AITER trees, with dispatch or layout changes when needed
for those kernels. `--no-kernel` disables the separate GEAK/KernelForge phase;
it does not restrict the custom specialist to host code. Each candidate needs
kernel correctness and latency evidence, proof that serving loads the changed
implementation, and matching unprofiled serving measurements. Deliver separate
patches and PR descriptions for vLLM or AITER; the operator raises the PRs.
This uses existing controls; no new Hyperloom runtime switches were introduced.

The prompt directs source-only work with the SA serving settings fixed. These
instructions guide the authoring agent; they do not mechanically prove novelty.
Review each patch's provenance, final launch and evidence before accepting it
as original work suitable for a new PR. Broad PR discovery remains disabled;
the specialist may submit a specifically justified dependency through the
normal integration path. Compare the original baseline, dependency alone,
and dependency plus the original change, attributing the new contribution's
gain to the last comparison.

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
already contains it. Drop duplicate novelty claims; reuse matching work only
as an attributed prerequisite for a distinct improvement.
The merged [vLLM #63116](https://github.com/vllm-project/vllm/pull/63116) fixes
decode MLA metadata allocation for a Kimi/DSpark case. Its dummy-weight startup
validation does not prove throughput improvement or explain this run's startup.

Change one cause at a time. Keep C64 and the workload fixed for the initial
comparison; a concurrency sweep is a separate experiment. Require matching
unprofiled before/after measurements and repeat promising results to distinguish
gains from noise. Run correctness checks with natural verification: SA's
synthetic speculative acceptance is a performance convention, not an accuracy
test. Treat analytical rooflines as estimates and collect counters separately
when measured bandwidth or compute limits are needed.
