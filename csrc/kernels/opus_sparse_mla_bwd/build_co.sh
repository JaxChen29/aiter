#!/bin/bash
# Rebuild the register-pinned code object of the sparse MLA training backward:
# hsa/gfx950/sparse_mla_bwd/opus_sparse_mla_bwd_gfx950_pin.co from sparse_mla_bwd_gfx950_pin.cu.  It holds the pinned
# dq (every head count, with the padding-wave variants) and the pinned dkv_partial for records of 96 / 128 heads, for Q/K
# 576 and 512; sparse_mla_bwd.cu loads it at run time (aiter/ops/opus/sparse_mla_bwd.py passes the path).  The stock
# ROCm compiler cannot build it: set LLVM_BIN to the bin directory of an LLVM with the amdgpu-named-reg-pin-std
# attributes (amdgpu_pin_vgpr / amdgpu_pin_agpr).
# -packed-fp32-ops: no v_pk_fma / v_pk_mul_f32 (they do not co-issue with an MFMA on gfx950), so the scalar softmax
# ops of dq are plain C.
set -e
cd "$(dirname "$0")"
: "${LLVM_BIN:?set LLVM_BIN to the bin directory of an amdgpu-named-reg-pin-std LLVM build}"
CSRC_INC=$(cd ../../include && pwd)
OUT=$(cd ../../.. && pwd)/hsa/gfx950/sparse_mla_bwd
mkdir -p "$OUT"
HIP_CLANG_PATH=$LLVM_BIN /opt/rocm/bin/hipcc -x hip sparse_mla_bwd_gfx950_pin.cu -I "$CSRC_INC" -std=c++20 -O3 \
  --offload-arch=gfx950 -D__HIPCC_RTC__ -Xclang -target-feature -Xclang -packed-fp32-ops \
  -Rpass-analysis=kernel-resource-usage --genco -o "$OUT/opus_sparse_mla_bwd_gfx950_pin.co" 2>&1 |
  grep -E "error|Spill|ScratchSize" | sort | uniq -c || true
echo "built $OUT/opus_sparse_mla_bwd_gfx950_pin.co"
