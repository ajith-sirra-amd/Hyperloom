<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Original Kimi kernel optimization from measured hotspots

Continue from the validated C64 synthetic baseline into a matched diagnostic
profile, then original source optimization. The gated AA dataset is awaiting
approval; this workload uses AA's public native AIPerf executable with random
prompts, not official AgentPerf trajectories.

Operator request, verbatim:

> Can we suggest to Profile -> Source Code Review -> Optimize, rather PR sreach ? I need original work. Respective PR authors can handle those PR's. I need new PR's that I can raise and advance.

> Hyperloom should not use existing PR's. It should do original kernel optimization that we can raise PR later in vLLM, AITER.

> It may cross check PR's if the proposed work is already a duplicated work.

> If new optimization needs the some work that match existing PR's, in that case, it can use existing work

The latest clarification permits existing PR work as a necessary dependency
for a distinct original optimization. Attribute and validate that dependency
separately; the new contribution and its incremental performance must remain
identifiable. This exception governs the earlier restriction on using PRs.

Optimize the fixed-length Kimi-K3.1 workload on eight MI355X GPUs through
original GPU kernel changes in vLLM or AITER. Review and improve the existing
served kernel implementations; originality concerns the new contribution, not
rewriting the libraries from scratch. Supporting dispatch or layout changes
are in scope when they enable the measured kernel improvement. Launcher or
server-flag tuning does not satisfy this task.

The baseline uses the exact frozen SA server recipe.
Keep its serving arguments, environment, topology, precision, speculation,
context limit and workload unchanged for performance comparisons. This task
does not run AgentX replay or reproduce the published SA throughput.

Freeze the current workload and serving stack for every candidate:

- Eight MI355X GPUs, TP8/DCP8, maximum sequences 72, C64.
- Total ISL142858, including one shared prefix of112896 and a random suffix
  of29962; OSL985, standard deviations0.
- 320 measured requests (5 times concurrency), plus64 separate warmups.
- Measured/warmup seeds0/1, eight client workers, streaming completions,
  temperature0, ignore_eos=true and server token counts.
- AA AIPerf commit `ea23bd262e8905686c32cd01ccd74d365d1aca39`.
- The pinned SA image and all remaining settings in `reference.sh`, including
  FP8 KV, the full graph ladder, CPU offload and DSpark synthetic acceptance3.46.

Use the same native executable, warmup and requests for baseline and candidate.
Do not substitute Hyperloom's default InferenceX client, change concurrency,
retune prefix reuse, or calibrate toward a published cache rate during this
comparison. Check that all320 measured requests and64 warmups succeed and that
observed token lengths match. Record duration; there is no minimum runtime.
Measure GPU and CPU cache-counter deltas over measured traffic, excluding warmup.
A shared-prefix fraction is not a measured cache-hit rate. Keep native exports,
server logs and actual resolved commands with each comparison.

Profile timings are diagnostic. Accept speedups only from matched unprofiled
runs. The earlier C48/960-request and two-workload plans are superseded for this
session. Published SA and AA scores identify references, not matched baselines.
Keep GPU runs exclusive and prepare the next useful experiment while the current
one runs. Follow this sequence without waiting for another approval.

Start from the current baseline's validated profile. Rank the top ten kernels
by summed GPU time, but inspect communication and host waits too. Bind each
selected hotspot to the code the server actually imports, with available
shapes, dtypes, call counts and dispatch evidence. Distinguish prefill, decode
and shared work only when evidence supports it. Missing source/shape evidence
is a reason to investigate further, not to invent a mapping.

Form a concrete hypothesis before editing: identify the wasted work and the
source mechanism that can remove it. Derive candidate changes from the profile
and the served code, and record that hypothesis before the duplicate check.
Use measured shapes, precision and execution dependencies to decide whether
fusion, memory access/layout, tiling, synchronization or redundant work is
worth changing. A kernel family name alone is not enough evidence.
Do not re-author, repackage or present someone else's upstream PR as this
session's original optimization. An existing PR may be applied or adapted
when it is needed to enable the proposed new work. Explain that dependency
before applying it, and keep it separate from the original patch. Do not
import unrelated optimization recipes or present flag-only tuning as the
original contribution.

Use upstream searches for focused duplicate/overlap and prerequisite checks
for the concrete mechanism. Check relevant open, merged and closed work in vLLM, AITER and
seungrokj/mum where accessible. If the same mechanism already exists, record
the evidence and drop the claim that it is a new contribution. It may still
serve as a dependency for a distinct, justified improvement; otherwise choose
another candidate. An incomplete search must be reported as incomplete;
absence of a match does not prove universal novelty. Cite related work and
explain any distinct contribution.

For each reused prerequisite, record the repository, PR URL, author, exact
commit, upstream status, required behavior and any adaptations. Check whether
the pinned image already includes it before applying anything. Preserve its
license and attribution. Submit dependency changes and the original kernel
change separately through the normal integration path. Retain three measured
states when a new dependency is needed: the original baseline, the baseline
with the dependency, and the dependency plus the new optimization. Attribute
the new optimization's uplift only to the last comparison; report the combined
stack's uplift separately. Validate correctness at each step.

Author one focused source patch per mechanism in the assigned worktree and
return it through the specialist deliverable contract for integrate_patch.
Do not mutate the live serving tree or publish a PR directly. Kernel work must
use the assigned source trees and validation path; new GPU work must stay
within the session's assigned resources. If a hotspot's implementation or
build path is unavailable, identify that missing evidence before proposing
an implementation. Keep upstream attribution and license headers intact.

Provide the problem, runtime-to-source evidence, hypothesis, patch, appropriate
correctness tests, measured before/after results and known limits. Kernel-only
speedups and profiled timings do not establish serving improvement. Acceptance
needs matching unprofiled fixed-length throughput and correctness evidence;
synthetic speculative acceptance is not an accuracy test. Recheck promising
results to distinguish improvements from measurement noise.

For each kernel candidate, validate outputs against its reference across the
observed shapes and relevant boundary cases, with dtype-appropriate tolerances.
Measure kernel latency separately and prove that the serving run loads the
changed implementation, including any required rebuild or JIT cache invalidation.
The serving comparison must report input and output throughput as well as
latency; a faster microbenchmark alone does not qualify the patch for delivery.

Prepare a separate upstream-ready patch and PR description for each validated
mechanism, targeting vllm-project/vllm or ROCm/aiter according to source ownership.
Include hardware/build/workload, input and output throughput,
latency, correctness and the duplicate-check coverage. The operator will review
and raise the PR. Include required upstream PRs and base commits so the new
patch contains only the original contribution. If no original improvement survives validation, report that
outcome without substituting an existing PR or overstating an unmeasured gain.
