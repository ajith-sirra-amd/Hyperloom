#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set -euo pipefail
[[ ${DIAGNOSE_RUN:-} =~ ^[0-9]+$ ]] || { printf 'Expected a numeric run ID\n' >&2; exit 2; }
printf 'Current host memory\n'
free -h
printf '\nRetained container termination events\n'
until_time=$(date --iso-8601=seconds)
for role in client server; do
    timeout 15s docker events --since 90m --until "$until_time" \
        --filter "container=kimi-sa-$role-$DIAGNOSE_RUN" --filter event=oom --filter event=die \
        --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}} exit={{.Actor.Attributes.exitCode}}' || true
done
printf '\nRecent kernel memory failures\n'
if sudo -n true 2>/dev/null; then
    timeout 20s sudo -n journalctl -k --since '-90 minutes' --no-pager \
        | grep -Ei 'out of memory|oom|killed process|memory cgroup' || true
else
    timeout 20s journalctl -k --since '-90 minutes' --no-pager \
        | grep -Ei 'out of memory|oom|killed process|memory cgroup' || true
fi
printf '\nKernel ring buffer memory failures\n'
timeout 30s docker run --rm --network none --cap-add SYSLOG --entrypoint dmesg \
    vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4 \
    --time-format iso | grep -Ei 'out of memory|oom|killed process|memory cgroup' | tail -80 || true
printf '\nCurrent GPU activity\n'
timeout 30s rocm-smi --showmeminfo vram --showuse --showpids --json || true
