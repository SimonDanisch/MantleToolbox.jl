# GEMM baselines: rocBLAS (7900 XTX), cuBLAS (RTX 4000 Ada) and Mantle's current
# `mul!` routing on the same GPUs through Vulkan. Column-major C[M,N] = A[M,K] * B[K,N].
# Timing: GPU-synchronised wall time over `reps` launches, slope between two rep counts so
# launch/sync overhead drops out; min and median over rounds.
# For vendor comparisons use explicit fp32 accumulation, and match TC on both sides:
#   matmul! = (C,A,B) -> AMDGPU.rocBLAS.gemm_ex!('N','N',1f0,A,B,0f0,C; compute_type=Float32)
#   matmul! = (C,A,B) -> CUDA.CUBLAS.gemm!('N','N',1f0,A,B,0f0,C; compute_type=Float32)
# Plain mul! can choose fp16 accumulation or a generic mixed-type fallback.
using LinearAlgebra, Printf
import KernelInterface as KI

const SHAPES = [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096),
                (2304, 4096, 576), (576, 4096, 2304), (1728, 4096, 576),
                (1152, 16384, 288), (4608, 1024, 1152), (4096, 64, 4096), (4096, 1, 4096)]

"""Per-call milliseconds from the slope of `n` and `4n` calls of `f`, `sync` waiting for the device."""
function slope_ms(f, sync; rounds = 5, target_ms = 40.0, warm_ms = 250.0)
    f(); sync()  # compilation must not consume the clock-ramp interval
    # keep the device busy until its clocks have ramped: an idle RTX 4000 Ada sits at
    # 210 MHz and measured 2.5, 10.8, 47.9 TFLOPS on three back-to-back timings
    t0 = time_ns()
    while (time_ns() - t0) / 1e6 < warm_ms
        f(); f(); f(); f(); sync()
    end
    t1 = (t0 = time_ns(); f(); sync(); (time_ns() - t0) / 1e6)
    n = clamp(round(Int, target_ms / max(t1, 1e-3)), 2, 2000)
    t(k) = (t0 = time_ns(); for _ in 1:k; f(); end; sync(); (time_ns() - t0) / 1e6)
    per = sort([(b = t(4n); a = t(n); (b - a) / (3n)) for _ in 1:rounds])
    return (min = per[1], med = per[cld(rounds, 2)])
end

tflops(M, N, K, ms) = 2.0 * M * N * K / (ms * 1e9)

function bench(alloc, sync, ::Type{TA}, ::Type{TC}; shapes = SHAPES, matmul! = mul!) where {TA, TC}
    rows = []
    for (M, N, K) in shapes
        A = alloc(rand(TA, M, K)); B = alloc(rand(TA, K, N)); C = alloc(zeros(TC, M, N))
        r = slope_ms(() -> matmul!(C, A, B), sync)
        push!(rows, (M = M, N = N, K = K, input = string(TA), output = string(TC), ms_min = round(r.min; digits = 4), ms_med = round(r.med; digits = 4),
                     tflops = round(tflops(M, N, K, r.med); digits = 2)))
    end
    rows
end
