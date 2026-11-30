#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Obtain the real AA workload before loading the model onto GPUs.
set -euo pipefail
sa_image='vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4'
client_revision='ea23bd262e8905686c32cd01ccd74d365d1aca39'
work_dir="${RUNNER_TEMP:?}/kimi-aa-v2-${GITHUB_RUN_ID:?}"
mkdir -p "$work_dir/input"
docker image inspect "$sa_image" --format 'SA image: {{.Id}}'

export HF_TOKEN="${HF_SECRET_TOKEN:-${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
hf_cache="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
hf_token_file="${HF_TOKEN_PATH:-$hf_cache/token}"
mounts=()
if [[ -d "$hf_cache/hub" ]]; then
    mounts+=(--mount "type=bind,src=$hf_cache/hub,dst=/hf-cache,readonly")
fi
if [[ -z "$HF_TOKEN" && -f "$hf_token_file" ]]; then
    mounts+=(--mount "type=bind,src=$hf_token_file,dst=/run/hf-token,readonly")
fi
printf 'Trying the pinned AA v2 manifest and Kimi recordings; no GPU devices are exposed.\n'
timeout 600s docker run --rm -i --user "$(id -u):$(id -g)" \
    --cap-drop ALL --security-opt no-new-privileges \
    --env HF_TOKEN --env HF_TOKEN_PATH=/run/hf-token --env HF_HOME=/tmp/huggingface \
    --env HF_HUB_CACHE=/hf-cache --env HF_HUB_DISABLE_PROGRESS_BARS=1 \
    --env HF_HUB_DISABLE_XET=1 --env HF_HUB_DOWNLOAD_TIMEOUT=60 \
    --mount "type=bind,src=$work_dir/input,dst=/input" "${mounts[@]}" \
    --entrypoint /opt/runtime-venv/bin/python3 "$sa_image" -u - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import shutil

from huggingface_hub import get_token, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError

repo = "ArtificialAnalysis/agentperf-v2"
revision = "8dbd94835e1ad960c023df6ff253b7b2745160f1"
print("Hugging Face credential available:", bool(get_token()), flush=True)
for name in ("manifest.json", "kimi-k3/public.dag.jsonl"):
    try:
        cached = try_to_load_from_cache(repo, name, revision=revision, repo_type="dataset")
        if isinstance(cached, str):
            path = Path("/input") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, path)
            print("Using cached dataset file:", name, flush=True)
        else:
            path = Path(hf_hub_download(repo, name, revision=revision,
                                       repo_type="dataset", local_dir="/input"))
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        print(f"AA_DATASET_DOWNLOAD_FAILED file={name} HTTP={status} error={type(exc).__name__}", flush=True)
        raise SystemExit("AA requires an approved Hugging Face account for this dataset; benchmark cannot start.") from None
    with path.open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    print(json.dumps({"file": name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}), flush=True)
print("AA_DATASET_DOWNLOAD_OK", flush=True)
PY

git init "$work_dir/client"
git -C "$work_dir/client" remote add origin https://github.com/ArtificialAnalysis/aiperf.git
git -C "$work_dir/client" fetch --depth 1 origin "$client_revision"
git -C "$work_dir/client" checkout --detach FETCH_HEAD
timeout 600s docker run --rm --user "$(id -u):$(id -g)" \
    --cap-drop ALL --security-opt no-new-privileges \
    --env UV_CACHE_DIR=/work/uv-cache --env UV_PYTHON_INSTALL_DIR=/work/python \
    --mount "type=bind,src=$work_dir,dst=/work" --workdir /work/client \
    --entrypoint /bin/bash "$sa_image" -c \
    'uv sync --locked --no-dev --python 3.12 && uv run --no-sync aiperf profile --help'
printf 'AA client and dataset prepared at %s\n' "$work_dir"
