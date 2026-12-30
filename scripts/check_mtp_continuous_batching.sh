#!/usr/bin/env bash
# Optional host and CUDA checks against a read-only PR67 checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
pr=${1:?supply the path to the reference checkout}
src=$pr/src/v2
g=$pr/external/onednn/third_party
mkdir -p .lake
work=$(mktemp -d "$PWD/.lake/track112.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR=$work
mkdir -p "$work/kernels/common"
cp "$src/kernels/common/ServingStepRules.h" "$work/kernels/common/"
patch -d "$work" -p3 --fuzz=0 < docs/mtp_continuous_batching_optimality.patch
includes=(-I"$work" -I"$pr/build_v2_cpu_avx2/generated/mtp-depth-replay" -I"$src"
          -I"$pr/src" -I"$pr/external/vendor")
g++ -std=c++20 -O2 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections \
    "${includes[@]}" -I"$g" -I"$g/gtest" -I"$pr/tests/v2/unit/kernels/common" \
    scripts/mtp_continuous_batching_replay.cpp "$src/execution/serving/PooledRecurrentCheckpoints.cpp" \
    "$g/gtest/src/gtest-all.cc" "$g/gtest/src/gtest_main.cc" -o "$work/replay"
"$work/replay"
if [[ ${2:-} == --cuda ]]; then
    nvcc --version
    for arch in sm_89 sm_90; do
        nvcc --std=c++20 -arch="$arch" --expt-relaxed-constexpr "${includes[@]}" -O3 \
            -Xptxas=-v -cubin "$src/kernels/cuda/serving/CUDAServingWindow.cu" \
            -o "$work/$arch.cubin" 2>"$work/ptxas" || { cat "$work/ptxas"; exit 1; }
        cuobjdump --dump-resource-usage "$work/$arch.cubin" >"$work/resources"
        entries=$(grep -c ' REG:' "$work/resources")
        test "$entries" -gt 0
        test "$(grep -c ' STACK:0 .* LOCAL:0 ' "$work/resources")" -eq "$entries"
        functions=$(grep -c "bytes stack frame" "$work/ptxas")
        test "$functions" -ge "$entries"
        test "$(grep -c ' 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$work/ptxas")" -eq "$functions"
        echo "$arch passed for $entries kernels, zero stack, local storage and spills"
    done
fi
