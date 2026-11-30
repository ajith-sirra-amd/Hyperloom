#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Read-only host checks. No image pull, model load or benchmark request.
set -euo pipefail
: "${MODEL_ROOT:?set the host model directory}"

printf 'GPU inventory and activity\n'
if command -v rocm-smi >/dev/null 2>&1; then
    timeout 30s rocm-smi --showproductname --showmeminfo vram --showuse --showpids --json || true
elif command -v amd-smi >/dev/null 2>&1; then
    timeout 30s amd-smi list --json || true
    timeout 30s amd-smi static --asic --json || true
    timeout 30s amd-smi process --json || true
elif command -v lspci >/dev/null 2>&1; then
    lspci -d 1002: || true
else
    printf 'No GPU inventory tool is on PATH.\n'
fi

printf '\nHost memory and storage\n'
free -h
df -h "$MODEL_ROOT" "${RUNNER_TEMP:-/tmp}" || true

printf '\nKimi model directories and configuration files\n'
if [[ -d "$MODEL_ROOT" ]]; then
    timeout 45s python3 - "$MODEL_ROOT" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
models = [
    ("moonshotai/Kimi-K3.1-Pro", "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"),
    ("Inferact/Kimi-K3.1-Pro-DSpark-e4e6e626", "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f"),
    ("Inferact/Kimi-K3.1-Pro-DSpark-e4e6e626-flat", "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f"),
]
for name, revision in models:
    path = root / name
    print(f'{path}: expected revision {revision}', flush=True)
    if not (path / 'config.json').is_file():
        print('  config.json missing')
        continue
    config = json.loads((path / 'config.json').read_text())
    print('  model_type:', config.get('model_type'), 'architectures:', config.get('architectures'))
    metadata = path / '.cache/huggingface/download'
    revisions = Counter(p.read_text().splitlines()[0] for p in metadata.rglob('*.metadata'))
    print('  HF download metadata revisions:', dict(revisions))
    indexes = list(path.glob('*.safetensors.index.json'))
    for index in indexes:
        shards = set(json.loads(index.read_text()).get('weight_map', {}).values())
        missing = [name for name in sorted(shards) if not (path / name).is_file()]
        print('  index:', index.name, 'shards:', len(shards), 'missing:', missing)
    if not indexes:
        print('  unindexed safetensors:', len(list(path.glob('*.safetensors'))))
    print('  Metadata and file presence do not replace content hash validation.')
PY
else
    printf 'Model directory is absent: %s\n' "$MODEL_ROOT"
fi

printf '\nServing container availability\n'
if command -v docker >/dev/null 2>&1; then
    timeout 15s docker version --format '{{.Server.Version}}' || true
    sa_image='vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4'
    if timeout 15s docker image inspect "$sa_image" --format '{{.Id}}'; then
        printf 'Inspecting serving executable and AA files inside the image (no GPU devices)\n'
        timeout 90s docker run --rm --network none --read-only \
            --tmpfs /tmp:rw,size=64m --cap-drop ALL --entrypoint /bin/bash "$sa_image" -c '
            command -v vllm python3 uv || true
            ls -l /opt/runtime-venv/bin/vllm 2>/dev/null || true
            python3 -c "import importlib.metadata as m; print(\"vllm version:\", m.version(\"vllm\"))"
            for directory in /app /workspace /opt /root /usr/local; do
                test -d "$directory" || continue
                timeout 10s find "$directory" -maxdepth 7 -type f \
                    \( -path "*/agentperf/run.py" -o -name "aa-rwlt*.jsonl" -o -name "*trajectory*assign*.json" \) \
                    -printf "%s\t%p\n" 2>/dev/null || true
            done
        ' || true
    fi
else
    printf 'Docker is not on PATH.\n'
fi

printf '\nAA client and dataset locations (bytes, path)\n'
IFS=: read -r -a search_roots <<< "${AA_SEARCH_ROOTS:-$HOME:/scratch:/share_nfs:/opt}"
for search_root in "${search_roots[@]}"; do
    [[ -d "$search_root" ]] || continue
    printf 'Searching %s (depth <= 6, time <= 45s)\n' "$search_root"
    timeout 45s find "$search_root" -maxdepth 6 \
        \( -type d \( -name .git -o -name .cache -o -name .venv -o -name node_modules -o -name models \) -prune \) -o \
        \( -type f \( -path '*/agentperf/run.py' -o -name 'aa-rwlt*.jsonl' -o -name '*trajectory*assign*.json' \) \
        -printf '%s\t%p\n' \) 2>/dev/null || true
done
if [[ -d "$MODEL_ROOT" ]]; then
    printf 'Searching code directories inside the model share (depth <= 8, time <= 60s)\n'
    timeout 60s find "$MODEL_ROOT" -maxdepth 8 \
        \( -type d \( -name .git -o -name .cache -o -name .venv -o -name node_modules -o -name blobs \) -prune \) -o \
        \( -type f \( -path '*/agentperf/run.py' -o -name 'aa-rwlt*.jsonl' -o -name '*trajectory*assign*.json' \) \
        -printf '%s\t%p\n' \) 2>/dev/null || true
fi

printf '\nClient tooling\n'
for tool in python3 uv cargo gh; do
    command -v "$tool" || true
done
if command -v gh >/dev/null 2>&1; then
    timeout 15s gh api repos/ArtificialAnalysis-External/agentperf-client \
        --jq '{full_name, default_branch}' || true
fi
printf '\nPreflight complete; benchmark readiness requires reviewing the evidence above.\n'
