<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Original Kimi optimization from measured hotspots

**Paused:** the operator changed the immediate task to SA-server performance
with the AA concurrent client. Follow [aa-client.md](aa-client.md) for that
measurement first. Do not launch the two fixed-length experiments or source
optimization from this prompt while the AA baseline is the active task.
The originality requirements below remain applicable to later optimization.

Operator request, verbatim:

> Can we suggest to Profile -> Source Code Review -> Optimize, rather PR sreach ? I need original work. Respective PR authors can handle those PR's. I need new PR's that I can raise and advance.

Optimize the fixed-length Kimi-K3.1 workload on eight MI355X GPUs through
original source changes. The baseline uses the exact frozen SA server recipe.
Keep its serving arguments, environment, topology, precision, speculation,
context limit and workload unchanged for performance comparisons. This task
does not run AgentX replay or reproduce the published SA throughput.

The operator requires two ordered fixed-length experiments. Both use total
ISL142858, OSL985, C48, random-length ratio 1, at least 960 measured requests
(20 times concurrency), and 48 separate warmup requests. These lengths are the
rounded SA mean input and actual generated output lengths. Keep the request
count, seeds, request order and warmup/cache-state preparation identical between
baseline and candidate within each experiment. Check that all requests succeed;
failed requests do not satisfy the minimum. Record duration with no minimum
runtime. If the count increases, rerun both comparison arms with that count.

Run 1: retain Hyperloom's original random fixed-length client behavior, with
shared prefix 0 and measured/warmup seeds 0/1. Preserve SA server-side prefix
caching. Report actual cache hits; zero intentionally shared prefix is not a
promise of zero cache hits. Establish the unmodified-server baseline and profile.

Run 2: keep the same total lengths, concurrency and SA server recipe, but
calibrate synthetic prefix reuse toward SA point 448458's measured cache rates:
GPU 78.6145436366% and CPU 15.9507057996%. Use an initial acceptance tolerance
of +/-1 absolute percentage point for each, and report achieved values and errors.
Verify the measured source's metric definitions and denominators before comparing;
the API's external-cache rate and theoretical reuse rate are separate metrics,
not substitutes. Missing or incompatible counters mean the match is unverified.

Run 2 workload preparation must precede its optimization session: Hyperloom's
current fixed client hardcodes shared prefix 0. Expose the underlying InferenceX
prefix control or prepare deterministic prefix groups as needed, without changing
Run 1 behavior or the serving stack. Keep prefix plus suffix equal to 142858;
the native client's random-input-len is the suffix when random-prefix-len is
nonzero. A shared-prefix fraction is only a starting estimate, not a cache-hit
setting. A single shared prefix may stay on GPU and fail the CPU target; adjust
prefix groups, working set and reuse order during calibration if required.
Archive the generated workload, seeds, tokenizer-verified lengths and cache
preparation, then freeze them before baseline/profile/optimization. Do not keep
retuning the workload for each source candidate to force a hit-rate match.

Measure cache counter deltas over the measured traffic only, excluding warmup,
startup and calibration; preserve raw samples and source/denominator evidence.
Do not average per-scrape percentages or assume generic prefix-cache counters
have the same semantics as SA's GPU/CPU breakdown. Hyperloom's kv_metrics.json
already records some prefix counters; add missing source/CPU evidence before
claiming a match. If the target cannot be reached, report the closest result
and remaining discrepancy instead of claiming SA-equivalent behavior.

Start each experiment's baseline from the same unmodified pinned SA image;
do not carry Run 1 source optimizations silently into Run 2's baseline. Keep
separate baseline, profile, Top 10 and candidate results for the two workloads.
Report code uplift against the corresponding workload's local baseline;
the Run 1 to Run 2 difference is a workload/cache effect, not a code speedup.
Diagnostic profiles and calibration runs are not throughput comparisons.

Start from the current baseline's validated profile. Rank the top ten kernels
by summed GPU time, but inspect communication and host waits too. Bind each
selected hotspot to the code the server actually imports, with available
shapes, dtypes, call counts and dispatch evidence. Distinguish prefill, decode
and shared work only when evidence supports it. Missing source/shape evidence
is a reason to investigate further, not to invent a mapping.

Form a concrete hypothesis before editing: identify the wasted work and the
source mechanism that can remove it. Derive candidate changes from the profile
and the served code. Do not harvest, apply, cherry-pick, re-author or repackage
someone else's upstream PR as this session's optimization. Do not import a
previous optimization recipe or present a flag-only change as original source
work.

Use upstream searches only as a focused duplicate/overlap check for the concrete
mechanism. Check relevant open, merged and closed work in vLLM, AITER and
seungrokj/mum where accessible. If the same mechanism already exists, record
the evidence, drop that candidate and choose another hotspot or a distinct
unaddressed mechanism. An incomplete search must be reported as incomplete;
absence of a match does not prove universal novelty. Cite related work and
explain any distinct contribution.

Author one focused source patch per mechanism in the assigned worktree and
return it through the specialist deliverable contract for integrate_patch.
Do not mutate the live serving tree or publish a PR directly. Kernel-source
changes are in scope when the assigned source trees and validation path
support them; new GPU work must stay within the session's assigned resources.

Provide the problem, runtime-to-source evidence, hypothesis, patch, appropriate
correctness tests, measured before/after results and known limits. Kernel-only
speedups and profiled timings do not establish serving improvement. Acceptance
needs matching unprofiled fixed-length throughput and correctness evidence;
synthetic speculative acceptance is not an accuracy test. Recheck promising
results to distinguish improvements from measurement noise.

Prepare a separate upstream-ready patch and PR description for each validated
mechanism, including hardware/build/workload, input and output throughput,
latency, correctness and the duplicate-check coverage. The operator will review
and raise the PR. If no original improvement survives validation, report that
outcome without substituting an existing PR or overstating an unmeasured gain.
