#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# SA point 448458: static server reference for Hyperloom --reference-script.
# This starts only the server if executed; see README.md for the test plan.
set -euo pipefail
profile_args=()
if [[ ${PROFILE:-0} == 1 ]]; then
    profile_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_activities":["CPU","CUDA"],"ignore_frontend":true,"torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_with_memory":false,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":false}')
fi

export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_MOE_SITUV2=1
export SAFETENSORS_FAST_GPU=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_FASTSAFETENSORS_QUEUE_SIZE=-1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_ROCM_AITER_MLA_ASM_PADDING=asm
export VLLM_ROCM_AITER_MLA_DCP_VERIFY=asm
export VLLM_ROCM_DCP_AITER_ALLGATHER=1
export VLLM_ROCM_DCP_VUP_RS=1
export VLLM_ROCM_DSA_MULTISTREAM=1
export VLLM_ROCM_MEM_HEADROOM_GIB=8
export VLLM_K3_SP_PREFILL=1
export VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1
export AITER_FLYDSL_SPARSE_MLA=1
export VLLM_ROCM_DSA_DCP_GLOBAL_KEY_PREFILL=1
export VLLM_ROCM_DSA_DCP_ROWSHARD_PREFILL=1
export VLLM_USE_DIRECT_DCP_A2A=0
export VLLM_USE_DIRECT_DCP_Q_GATHER=0
export VLLM_USE_DIRECT_DCP_KV_GATHER=0
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_FLYDSL_STAGE2_FP8=0
export AITER_BF16_FP8_MOE_BOUND=0
export HSA_NO_SCRATCH_RECLAIM=1
export THP_MEM_ALLOC_ENABLE=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export PYTHONNOUSERSITE=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export PYTHONHASHSEED=42

/opt/runtime-venv/bin/vllm serve /data/models/moonshotai/Kimi-K3.1-Pro \
    --served-model-name moonshotai/Kimi-K3.1-Pro \
    --tensor-parallel-size 8 \
    --decode-context-parallel-size 8 \
    --dcp-comm-backend a2a \
    --cp-kv-cache-interleave-size 1 \
    --trust-remote-code \
    --moe-backend auto \
    --seed 7 \
    --language-model-only \
    --load-format fastsafetensors \
    --max-model-len 1048576 \
    --enable-prefix-caching \
    --prefix-match-unit 1152 \
    --kv-cache-dtype fp8 \
    --mamba-ssm-cache-dtype float32 \
    --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
    --additional-config '{"kda_prefill_backend":"fused"}' \
    --max-num-batched-tokens 10240 \
    --gpu-memory-utilization 0.91 \
    --stream-interval 10 \
    --disable-uvicorn-access-log \
    --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":224875000000,"lazy_offload":false}}' \
    --max-num-seqs "${MAX_NUM_SEQS:-48}" \
    --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":10240,"custom_ops":["+fused_rms_norm_gated"],"cudagraph_capture_sizes":[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,165,170,175,180,185,190,195,200,205,210,215,220,225,230,235,240,256,288,320,352,384,416,448,480,512,640,768,896,1024,1280,1536,1792,2048,2560,3072,3584,4096,4608,5120,6144,6400,7168,8192,8704,10240]}' \
    --speculative-config '{"method": "dspark", "model": "/data/models/Inferact/Kimi-K3.1-Pro-DSpark", "revision": "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f", "num_speculative_tokens": 4, "attention_backend": "TRITON_ATTN", "kv_cache_dtype": "fp8", "draft_sample_method": "probabilistic", "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.46}' \
    --device-ids 0,1,2,3,4,5,6,7 "${profile_args[@]}"
