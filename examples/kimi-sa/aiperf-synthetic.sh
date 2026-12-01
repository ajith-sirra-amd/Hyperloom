#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Runs inside the separate client container, using AA's pinned aiperf checkout.
set -euo pipefail
cd /work/client
# Long-context dataset preparation can exceed AIPerf's five-minute setup limit.
export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1200
export AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1260
common=(
    uv run --no-sync aiperf profile
    --url http://127.0.0.1:8000
    --model moonshotai/Kimi-K3.1-Pro
    --endpoint-type completions --streaming
    --tokenizer /data/models/moonshotai/Kimi-K3.1-Pro --tokenizer-trust-remote-code
    --prompt-corpus random --random-corpus-style vllm
    --isl 29962 --isl-stddev 0 --osl 985 --osl-stddev 0
    --num-prefix-prompts 1 --prefix-prompt-length 112896
    --concurrency 64 --max-workers 8
    --extra-inputs '{"ignore_eos":true,"temperature":0}'
    --use-server-token-count
    --request-timeout-seconds 1200 --failed-request-threshold 0.01
    --no-gpu-telemetry --ui none --server-metrics-formats json jsonl
)
printf '%q ' "${common[@]}"
printf '\n'
# Separate seeds prevent complete warmup prompts from recurring in measurement.
"${common[@]}" --random-seed 1 --request-count 64 --artifact-dir /work/results/warmup
measured=("${common[@]}" --random-seed 0 --request-count 320 --artifact-dir /work/results/measured)
if [[ ${PROFILE:-0} == 1 ]]; then
    python3 /scripts/profile_capture.py --results /work/results --delay 120 --seconds 30 -- "${measured[@]}"
    python3 /scripts/profile_report.py /work/results
else
    "${measured[@]}"
fi
