#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set -euo pipefail
[[ ${STOP_CONTAINER:-} =~ ^[a-f0-9]{64}$ ]] || { printf 'Expected a full Docker container ID\n' >&2; exit 2; }
container_name=$(docker inspect --format '{{.Name}}' "$STOP_CONTAINER")
[[ $container_name =~ ^/kimi-sa-(server|client)-[0-9]+$ ]] || {
    printf 'Refusing to stop a container outside the Kimi benchmark: %s\n' "$container_name" >&2
    exit 2
}
printf 'Target: %s %s\n' "$STOP_CONTAINER" "$container_name"
printf '\nGPU memory before container kill\n'
date --iso-8601=seconds
timeout 30s rocm-smi --showmeminfo vram --showuse --showpids --json
kill_status=0
running=$(docker inspect --format '{{.State.Running}}' "$STOP_CONTAINER")
if [[ $running == true ]]; then
    timeout 35s docker kill --signal KILL "$STOP_CONTAINER" || kill_status=$?
else
    printf 'Container has already stopped.\n'
fi
printf 'Docker kill exit code: %s\n' "$kill_status"
# Docker can report an exited init while workers still occupy its cgroup.
# This helper has no GPU devices and can signal only the validated cgroup.
scripts=$(cd "$(dirname "$0")" && pwd)
timeout 30s docker run --rm --network none --pid host --read-only \
    --cap-drop ALL --cap-add KILL --security-opt no-new-privileges \
    --env STOP_CONTAINER \
    --mount "type=bind,src=$scripts,dst=/scripts,readonly" \
    --entrypoint /opt/runtime-venv/bin/python3 \
    vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4 \
    /scripts/kill-container-processes.py
for delay in 0 15 30; do
    sleep "$delay"
    printf '\nContainer and GPU memory after kill\n'
    date --iso-8601=seconds
    docker inspect --format '{{.Id}} {{json .State}}' "$STOP_CONTAINER"
    timeout 30s rocm-smi --showmeminfo vram --showuse --showpids --json
done
running=$(docker inspect --format '{{.State.Running}}' "$STOP_CONTAINER")
if [[ $running == true ]]; then
    printf 'Container remains running after SIGKILL; no host reset attempted.\n' >&2
    exit 1
fi
exit 0
