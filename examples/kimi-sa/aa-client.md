<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# SA server with the Artificial Analysis client

The active plan is to measure the frozen SA Kimi-K3.1-Pro server recipe with
the AA concurrent agentic client. The two fixed-length Hyperloom experiments
are on hold. First collect unprofiled performance; choose subsequent profiling
and original source optimization from those results.

The operator confirmed the Hyperloom runner is alive and authorized its use.
Run the read-only `Kimi SA runner preflight` workflow on `hyperloom-mi355x` to
verify hardware, model snapshots, serving image and AA client/data availability.
The workflow is manual-only after its initial registration. Optional
`prepare_image=true` stages the pinned SA image with a 20-minute pull timeout;
it does not load the model or run a client.
Benchmark execution requires the real AA participant client and tuning data.
This document is a preparation plan, not a measured result.

Preparation on November 30 verified eight idle MI355X/gfx950 devices and
approximately 2.9 TiB available host RAM. The exact SA image digest was pulled
successfully. Bounded searches of the runner's home, shared storage and code
directories found no concurrent AA client or real tuning/assignment files.
The participant repository remains inaccessible to the available credentials.

The main checkpoint's download metadata names revision
`6d0a0202956796543364d666ab19c6ad1a494ee1`. Comparing its published Hugging Face
file manifest with SA revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` found
only `encoding_k3.py` differs; all 96 weight-shard identifiers match. This is
manifest evidence, not a hash verification of the runner's weight contents.
Before launch, pin SA's tokenizer source in an isolated mount or use its exact
snapshot, and verify the released draft files. Do not mutate shared model files.

## Server and workload

Use [reference.sh](reference.sh), the pinned SA point 448458 image, main and
DSpark checkpoint revisions documented in [README.md](README.md), and eight
MI355X GPUs. Preserve all serving performance settings, including TP8/DCP8,
the 48-sequence scheduler cap, CPU offload and synthetic speculative acceptance.
Bind the operator's model root read-only to `/data/models`, after verifying
the checkpoint subdirectories and revisions. Archive the final server command,
environment, image digest and checkpoint revisions before measuring.

Planned client phases are **C48**, aligned with SA's high-concurrency point,
and **C64**, for the previously requested AA concurrency. C64 is a client load;
do not change the server's `--max-num-seqs 48` to match it. Queueing is part of
that phase's result. Both phases run against the same server configuration.

Use AA's native variable-length trajectories, tool delays, assignment rules
and sampling configuration. The prior fixed ISL142858/OSL985, 960-request count,
48-request synthetic warmup and synthetic cache-hit calibration do not apply.
Prefix reuse comes from the AA workload. Preserve the SA synthetic acceptance
setting as requested and identify it in the report: this performance measurement
does not validate natural speculative acceptance or output quality.

## Correct client and access requirements

The concurrent participant client is
[`ArtificialAnalysis-External/agentperf-client`](https://github.com/ArtificialAnalysis-External/agentperf-client).
The current credentials returned HTTP404 on November 30, 2026. A mounted,
authorized checkout is also sufficient. Record its exact commit and inspect
its own configuration schema and help before execution.

The existing InferenceX srt-slurm AgentPerf integration documents this launch
shape, from inside the prepared client checkout:

```bash
uv run --no-sync python agentperf/run.py \
  --config "$AA_CONFIG" \
  --base-url http://127.0.0.1:8000/v1 \
  --model moonshotai/Kimi-K3.1-Pro \
  --concurrencies 48,64 \
  --request-log-path "$RESULT_DIR/requests.jsonl" \
  --results-dir "$RESULT_DIR"
```

`AA_CONFIG` must be the participant client's validated workload YAML, with
real trajectory and assignment-file paths. `RESULT_DIR` must be a fresh local
result directory. The client environment, including its streaming backend,
must already be prepared; `--no-sync` does not install it. The launch shape
is verified against the public integration, not the currently inaccessible
client revision. Validate the available checkout's CLI before running it.
Keep client dependencies separate from the pinned serving environment.

AA's [methodology](https://artificialanalysis.ai/methodology/agentperf) says
participants receive a **500-trajectory / 18,997-prompt tuning subset**. Its
full evaluation dataset remains private. Obtain the actual tuning data and
deterministic assignment file, record hashes, and use the participant workload
configuration. The small similarly named files in srt-slurm's test fixtures
are placeholders and must not be used as benchmark data.

The public [`agentperf-local`](https://github.com/ArtificialAnalysis/aa-agentperf-local)
is a different client. At inspected commit
`1fe80568c1e4b81b338ef276ccc6874a36d3704d` (0.3.4), it runs one sequential agent
over eight tasks / 168 turns and has no concurrency flag. It can attach to the
SA server for a separately labeled single-agent measurement, but does not
provide the requested C48/C64 experiment. Do not silently substitute it or
present multiple independent local-client processes as AA's concurrent harness.

## Measurement and reporting

The current AA methodology requires each phase to meet all of:

- At least 30 completed trajectories overall.
- At least three completed trajectories per simulated agent.
- At least ten minutes of steady-state measurement.
- Steady-state metrics include periods where all agents have been active for
  at least 30 seconds at target concurrency.

At C48 and C64, the per-agent rule implies at least 144 and 192 completed
trajectories respectively. These are trajectories, not individual requests.
AA documents a 16K request output cap and creator-recommended sampling at
maximum reasoning effort. Validate the participant client's implementation
and configuration of these rules; a phase timeout alone is not a successful
measurement. Keep setup, readiness and client preparation outside timing.

Collect raw request and phase results plus server metric samples over the
same measured windows. Report each concurrency separately:

- Input, output and total throughput, both aggregate and per GPU (eight GPUs).
- AA's per-request speed statistics, including P25, plus TTFT and latency.
- Successful/failed requests, trajectory completions and measured duration.
- Observed GPU/CPU cache hits, queueing and speculative-acceptance evidence.
- Workload/client/server provenance and any unmet phase or compatibility checks.

Input throughput includes cached prompt tokens. Use measured-window server
counter deltas according to the AA metric definitions; distinguish them from
uncached prefill work and from client-only throughput if server counters are
unavailable. Preserve missing metrics as unavailable.

The previously linked [AA configuration](https://artificialanalysis.ai/hardware-inference-stack/configs?highlight=80cc887d-cf83-4d49-922b-798cfb90716c&model=kimi-k3)
serves **Kimi K3**, with different model/draft revisions and an older vLLM/ROCm
image. Our frozen SA recipe serves **Kimi-K3.1-Pro**. Report this experiment as
the SA serving stack with the AA tuning workload; it is neither an official
AA score nor a controlled speedup over that Kimi K3 result. A controlled
server comparison needs the same model, client, dataset and measurement rules.
