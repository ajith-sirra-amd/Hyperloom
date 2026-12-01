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
gpu_state=$(mktemp)
timeout 30s rocm-smi --showmeminfo vram --showuse --showpids --json > "$gpu_state" || true
cat "$gpu_state"
python3 - "$gpu_state" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

data = json.loads(Path(sys.argv[1]).read_text())
pids = [key[3:] for key in data.get('system', {}) if key.startswith('PID') and key[3:].isdigit()]
for pid in pids:
    subprocess.run(['ps', '-p', pid, '-o', 'user,pid,ppid,lstart,state,wchan:32,args'], check=False)
    for name in ('cgroup', 'status'):
        path = Path('/proc') / pid / name
        try:
            content = path.read_text()
        except (FileNotFoundError, PermissionError) as error:
            print(f'{path}: {error}')
            continue
        if name == 'status':
            content = '\n'.join(line for line in content.splitlines() if line.startswith(('Name:', 'State:', 'PPid:', 'NSpid:')))
        print(f'{path}:\n{content}')
PY
rm -f "$gpu_state"
printf '\nRetained container identities for this run\n'
for role in client server; do
    docker inspect --format '{{.Id}} {{json .State}}' "kimi-sa-$role-$DIAGNOSE_RUN" 2>/dev/null || true
done
