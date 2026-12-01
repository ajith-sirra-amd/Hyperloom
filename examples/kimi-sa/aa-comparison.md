<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Compare SA and AA serving settings

The **Kimi SA runner** workflow accepts `server_recipe=sa` (default) or
`server_recipe=aa`. Both use the pinned SA image, the same verified Kimi-K3.1-Pro
and DSpark checkpoints, and the unchanged native AA synthetic client:
C64, total ISL142858, OSL985, one112896-token prefix,320 measured requests,
64 independent warmups, and measured/warmup seeds0/1.

`aa` applies the serving flags and exported environment from
[AA configuration80cc887d-cf83-4d49-922b-798cfb90716c](https://artificialanalysis.ai/hardware-inference-stack/configs?highlight=80cc887d-cf83-4d49-922b-798cfb90716c&model=kimi-k3),
checked December1,2026. [aa-reference.sh](aa-reference.sh) records the published
command's SHA256. The public command uses Kimi-K3 and a different image; this
comparison adapts its executable, model/draft paths, served name and port to
the current SA stack. The draft attention backend is also adapted to
`TRITON_ATTN`: the K3.1 DSpark model uses non-MLA sliding-window attention,
which the published `ROCM_AITER_MLA` choice rejects during startup in this image
(`non-MLA not supported`, `sliding window not supported`). This is the backend
used successfully by the SA recipe. Block rejection sampling stays enabled.
Cache block size is explicitly 1088 tokens. This image otherwise selects 1056
for the K3.1 hybrid cache; that is not divisible by 64, so its FP8 indexer
falls back to a Torch reference containing a CPU scalar read and fails during
graph capture. 1088 is the next multiple of 64 and keeps the FP8 indexer path.
The container uses the existing GPU device mounts.
It is a comparison of serving settings on K3.1, not a reproduction of the
published AA model/image or its AgentPerf dataset.

| Setting | Current SA recipe | AA recipe |
| --- | --- | --- |
| Client concurrency | 64 | 64 |
| Maximum sequences | 72 | 96 |
| Maximum batched tokens | 10240 | 8192 |
| CPU KV bytes per rank | 224875000000 | 150000000000 |
| Memory utilization | 0.91 | 0.90 |
| Quick-reduce quantization | NONE | INT4 |
| Breakable graphs | Enabled | Disabled |
| Largest configured graph capture | 10240 | 480 |
| Draft attention backend | TRITON_ATTN | TRITON_ATTN (compatibility adaptation) |
| Cache block size | Automatic | 1088 (FP8 indexer alignment) |
| Rejection sampler | Synthetic acceptance3.46 | Block verification |

Save the resolved graph mode as well as the requested flags. With breakable
graphs disabled, this image warns that the loaded K3.1 model has no compiled
submodule and resolves `FULL_AND_PIECEWISE` to `FULL_DECODE_ONLY`. The AA-side
prefill therefore does not have the requested piecewise graph coverage on
this stack; account for that when interpreting the comparison.

Dispatch `run_synthetic=true` and `profile_synthetic=false` for each performance
measurement. The workflow also supports a separate profiled diagnostic pass.
GPU occupancy is checked before preparation and again immediately before
server launch. Save the selected recipe, effective reference script, image
digest, client command, model checks, server log and native client exports.

Validate all requests and token lengths before comparing input/output/total
throughput, TTFT and inter-token latency, measured prefix-cache counters and
speculative acceptance. Report startup time separately from measurement.
Different rejection samplers mean the two recipes do different verification
work; a throughput difference alone does not establish a kernel improvement
or equivalent output correctness. Any later original source patch still needs
matched settings and natural-acceptance correctness checks.
