#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# AA configuration 80cc887d-cf83-4d49-922b-798cfb90716c, checked December 1, 2026.
# Adaptations: SA interpreter/image, local K3.1 checkpoints, served name and port,
# TRITON_ATTN for the K3.1 draft, and 64-aligned FP8 indexer cache pages.
# Serving flags and exports otherwise follow the published Kimi K3 command.
# Published command SHA256: 418e7f77a88ebf0c2e67702db54c69de1e162ad3379542fbbdef23c436d1c1d5
set -euo pipefail
profile_args=()
if [[ ${PROFILE:-0} == 1 ]]; then
    profile_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_activities":["CPU","CUDA"],"ignore_frontend":true,"torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_with_memory":false,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":false}')
fi

export HF_HOME=/cache
export HF_HUB_OFFLINE=1
export VLLM_ROCM_AITER_MLA_ASM_PADDING=asm
export VLLM_ROCM_USE_AITER=1
export SAFETENSORS_FAST_GPU=1
export VLLM_ROCM_USE_AITER_MOE_SITUV2=1
export AITER_BF16_FP8_MOE_BOUND=0
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
export HSA_NO_SCRATCH_RECLAIM=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export VLLM_USE_DIRECT_DCP_A2A=0
export VLLM_USE_DIRECT_DCP_Q_GATHER=0
export VLLM_USE_DIRECT_DCP_KV_GATHER=0
export VLLM_ROCM_AITER_MLA_DCP_VERIFY=asm
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export PYTHONHASHSEED=42

exec /opt/runtime-venv/bin/vllm serve /data/models/moonshotai/Kimi-K3.1-Pro \
    --served-model-name moonshotai/Kimi-K3.1-Pro \
    --host 127.0.0.1 \
    --port 8000 \
    --trust-remote-code \
    --moe-backend auto \
    --tensor-parallel-size 8 \
    --load-format fastsafetensors \
    --gpu-memory-utilization 0.9 \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser kimi_k3 \
    --reasoning-parser kimi_k3 \
    --max-model-len 1048576 \
    --enable-prefix-caching \
    --kv-cache-dtype fp8 \
    --block-size 1088 \
    --attention-config '{"mla_prefill_backend":"ROCM_AITER_FA"}' \
    --stream-interval 10 \
    --decode-context-parallel-size 8 \
    --dcp-comm-backend a2a \
    --max-num-seqs 96 \
    --max-num-batched-tokens 8192 \
    --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":480,"custom_ops":["+fused_rms_norm_gated"],"cudagraph_capture_sizes":[2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,110,112,114,116,118,120,122,124,126,128,130,132,134,136,138,140,142,144,146,148,150,152,154,156,158,160,162,164,166,168,170,172,174,176,178,180,182,184,186,188,190,192,194,196,198,200,202,204,206,208,210,212,214,216,218,220,222,224,226,228,230,232,234,236,238,240,242,244,246,248,250,252,254,256,258,260,262,264,266,268,270,272,274,276,278,280,282,284,286,288,290,292,294,296,298,300,302,304,306,308,310,312,314,316,318,320,322,324,326,328,330,332,334,336,338,340,342,344,346,348,350,352,354,356,358,360,362,364,366,368,370,372,374,376,378,380,382,384,386,388,390,392,394,396,398,400,402,404,406,408,410,412,414,416,418,420,422,424,426,428,430,432,434,436,438,440,442,444,446,448,450,452,454,456,458,460,462,464,466,468,470,472,474,476,478,480]}' \
    --speculative-config '{"model":"/data/models/Inferact/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":4,"method":"dspark","attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
    --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":150000000000,"lazy_offload":false}}' \
    "${profile_args[@]}"
