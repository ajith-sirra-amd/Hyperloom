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
        --filter "container=kimi-sa-$role-$DIAGNOSE_RUN" --filter event=oom --filter event=die --filter event=kill \
        --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}} exit={{.Actor.Attributes.exitCode}} signal={{.Actor.Attributes.signal}}' || true
done
printf '\nRecent kernel memory failures\n'
if sudo -n true 2>/dev/null; then
    timeout 20s sudo -n journalctl -k --since '-90 minutes' --no-pager \
        | grep -Ei 'out of memory|oom|killed process|memory cgroup' || true
else
    timeout 20s journalctl -k --since '-90 minutes' --no-pager \
        | grep -Ei 'out of memory|oom|killed process|memory cgroup' || true
fi
printf '\nCurrent containers\n'
docker ps --format '{{.ID}} {{.Names}} {{.Image}} {{.Status}}'
printf '\nCurrent serving processes\n'
serving_pids=$(pgrep -d, -f '[v]llm::|[V]LLM::|[v]llm serve|[h]yperloom optimize' || true)
if [[ -n $serving_pids ]]; then
    ps -p "$serving_pids" -o user,pid,ppid,lstart,args
fi
printf '\nCurrent GPU activity\n'
timeout 30s rocm-smi --showmeminfo vram --showuse --showpids --json || true
