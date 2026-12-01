#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set -euo pipefail
: "${MODEL_ROOT:?set the host model directory}"
sa_image='vllm/vllm-openai-rocm:kimi-k31-712d9eb@sha256:7c167350f127a3019ac2c2fc99f6d3229356e8e8e033a7634c3201f072f0ecf4'
client_revision='ea23bd262e8905686c32cd01ccd74d365d1aca39'
scripts=$(cd "$(dirname "$0")" && pwd)
server_recipe=${SERVER_RECIPE:-sa}
case "$server_recipe" in
    sa) server_script=reference.sh; max_num_seqs=72 ;;
    aa) server_script=aa-reference.sh; max_num_seqs=96 ;;
    *) printf 'SERVER_RECIPE must be sa or aa\n' >&2; exit 2 ;;
esac
work_dir="${RUNNER_TEMP:?}/kimi-synthetic-${GITHUB_RUN_ID:?}"
server_name="kimi-sa-server-${GITHUB_RUN_ID}"
client_name="kimi-sa-client-${GITHUB_RUN_ID}"
mkdir -p "$work_dir/results/profiles/torch" "$work_dir/model-check"

cleanup() {
    code=$?
    trap - EXIT
    docker logs "$server_name" > "$work_dir/results/server.log" 2>&1 || true
    for role in client server; do
        docker inspect --format '{{json .State}}' "kimi-sa-$role-$GITHUB_RUN_ID" \
            > "$work_dir/results/$role-container-state.json" 2>/dev/null || true
    done
    docker rm -f "$client_name" "$server_name" >/dev/null 2>&1 || true
    if [[ -n ${log_pid:-} ]]; then kill "$log_pid" 2>/dev/null || true; fi
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

docker image inspect "$sa_image" --format '{{json .RepoDigests}}' | tee "$work_dir/results/image.json"
timeout 30s rocm-smi --showproductname --showmeminfo vram --showuse --json > "$work_dir/results/gpus-before.json"
python3 "$scripts/check-gpus.py" "$work_dir/results/gpus-before.json"
timeout 600s python3 "$scripts/prepare-models.py" "$MODEL_ROOT" "$work_dir/model-check" \
    | tee "$work_dir/results/model-validation.txt"
git init "$work_dir/client"
git -C "$work_dir/client" remote add origin https://github.com/ArtificialAnalysis/aiperf.git
git -C "$work_dir/client" fetch --depth 1 origin "$client_revision"
git -C "$work_dir/client" checkout --detach FETCH_HEAD
printf '%s\n' "$client_revision" > "$work_dir/results/client-commit.txt"
cp "$scripts/$server_script" "$work_dir/results/reference.sh"
cp "$scripts/aiperf-synthetic.sh" "$work_dir/results/"
printf '%s\n' "$server_recipe" > "$work_dir/results/server-recipe.txt"

mounts=(
    --mount "type=bind,src=$MODEL_ROOT/moonshotai/Kimi-K3.1-Pro,dst=/data/models/moonshotai/Kimi-K3.1-Pro,readonly"
    --mount "type=bind,src=$MODEL_ROOT/Inferact/Kimi-K3.1-Pro-DSpark-e4e6e626,dst=/data/models/Inferact/Kimi-K3.1-Pro-DSpark,readonly"
    --mount "type=bind,src=$work_dir/model-check/encoding_k3.py,dst=/data/models/moonshotai/Kimi-K3.1-Pro/encoding_k3.py,readonly"
    --mount "type=bind,src=$scripts,dst=/scripts,readonly"
)
client_args=(
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges
    --env UV_CACHE_DIR=/work/uv-cache --env UV_PYTHON_INSTALL_DIR=/work/python
    --env HF_HOME=/work/hf-cache --env XDG_CACHE_HOME=/work/cache
    --env PYTHONUNBUFFERED=1 --env AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES=64
    --env PROFILE="${PROFILE:-0}" --env TZ=UTC
    --mount "type=bind,src=$work_dir,dst=/work" "${mounts[@]}"
    --workdir /work/client --entrypoint /bin/bash
)
timeout 900s docker run --rm --name "$client_name" "${client_args[@]}" "$sa_image" -c \
    'uv sync --locked --no-dev --python 3.12 --default-index https://pypi.org/simple && uv run --no-sync aiperf profile --help > /work/results/client-help.txt && uv run --no-sync python /scripts/check-token-lengths.py generate /work/check-prompts.json && /opt/runtime-venv/bin/python3 /scripts/check-token-lengths.py check /work/check-prompts.json' \
    2>&1 | tee "$work_dir/results/client-setup.log"
if [[ ${PROFILE:-0} == 1 ]]; then
    docker run --rm --name "$client_name" --network none "${client_args[@]}" "$sa_image" \
        -c '/opt/runtime-venv/bin/python3 /scripts/profile_capabilities.py /work/results'
fi
timeout 30s rocm-smi --showproductname --showmeminfo vram --showuse --json > "$work_dir/results/gpus-before-server.json"
python3 "$scripts/check-gpus.py" "$work_dir/results/gpus-before-server.json"
printf 'Client ready. Starting recipe %s on the pinned SA image; outer readiness deadline is 45 minutes.\n' "$server_recipe"
docker run -d --name "$server_name" --device /dev/kfd --device /dev/dri \
    --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    --env MAX_NUM_SEQS="$max_num_seqs" --env PROFILE="${PROFILE:-0}" \
    --mount "type=bind,src=$work_dir/results/profiles/torch,dst=/profiles" \
    "${mounts[@]}" --entrypoint /bin/bash "$sa_image" "/scripts/$server_script"
docker logs -f "$server_name" 2>&1 &
log_pid=$!
deadline=$((SECONDS + 2700))
ready=0
while ((SECONDS < deadline)); do
    if [[ $(docker inspect --format '{{.State.Running}}' "$server_name") != true ]]; then
        printf 'Server exited before readiness.\n' >&2
        exit 1
    fi
    if docker exec "$server_name" /opt/runtime-venv/bin/python3 -c \
        'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3)' >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 10
done
if ((ready == 0)); then
    printf 'Server startup exceeded 45 minutes; stopping this run.\n' >&2
    exit 1
fi
printf 'Server healthy; running 64 warmups then 320 measured requests at C64, max sequences %s.\n' "$max_num_seqs"
timeout 7200s docker run --name "$client_name" --network "container:$server_name" \
    "${client_args[@]}" "$sa_image" /scripts/aiperf-synthetic.sh \
    2>&1 | tee "$work_dir/results/client.log"
