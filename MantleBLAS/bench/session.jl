# Benchmark session for MantleBLAS: devices, a correctness check against Float64 and slope
# timing. The package source is included as a fresh module, not loaded with `using`: a
# kernel edit keeps the same kernel type, and Mantle's per-device kernel cache would hand
# back the pipeline compiled before it.
using Mantle, Lava, LinearAlgebra
import KernelInterface as KI
include(joinpath(@__DIR__, "baselines.jl"))
include(joinpath(@__DIR__, "..", "src", "MantleBLAS.jl"))

cfg(AT, STM, STN, WM, WN, KA, PAD, EXACT, ST; G = 8, I = Int32) = MantleBLAS.Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST}
fits(d, c) = MantleBLAS.smem_bytes(c) <= Mantle.caps(d).sharedbudget

function check(d, cfg, M, K, N; tA = false, tB = false, α = 1f0, β = 0f0, Ta = Float32, Tc = Float32, bias = false, static = false)
    Ah = rand(Ta, tA ? (K, M) : (M, K)) .- Ta(0.5); Bh = rand(Ta, tB ? (N, K) : (K, N)) .- Ta(0.5)
    Ch = rand(Tc, M, N) .- Tc(0.5); bh = rand(Float32, M)
    Ad = KI.allocate(d, Ta, size(Ah)); copyto!(Ad, Ah); Bd = KI.allocate(d, Ta, size(Bh)); copyto!(Bd, Bh)
    Cd = KI.allocate(d, Tc, (M, N)); copyto!(Cd, Ch)
    bd = bias ? (x = KI.allocate(d, Float32, (M,)); copyto!(x, bh); x) : nothing
    L = MantleBLAS.launch(cfg, Cd, tA ? transpose(Ad) : Ad, tB ? transpose(Bd) : Bd; α, β, bias = bd, static)
    Mantle.runlaunches!(d, [L]); KI.synchronize(d)
    ref = α .* (Float64.(tA ? Ah' : Ah) * Float64.(tB ? Bh' : Bh)) .+ β .* Float64.(Ch) .+ (bias ? Float64.(bh) : 0.0)
    Float32(maximum(abs.(Float64.(Array(Cd)) .- ref)) / maximum(abs.(ref)))
end

function timecfg(d, cfg, M, N, K; Ta = Float32, Tc = Float32, static = false)
    A = KI.allocate(d, Ta, (M, K)); copyto!(A, rand(Ta, M, K)); B = KI.allocate(d, Ta, (K, N)); copyto!(B, rand(Ta, K, N))
    C = KI.allocate(d, Tc, (M, N))
    L = [MantleBLAS.launch(cfg, C, A, B; static)]
    r = slope_ms(() -> Mantle.runlaunches!(d, L), () -> KI.synchronize(d))
    round(tflops(M, N, K, r.med); digits = 1)
end

"""TFLOPS of `gemm!` (selection included) for one shape, with the config it chose."""
function e2e(d, M, N, K, T; ranking = nothing)
    A = KI.allocate(d, T, (M, K)); copyto!(A, rand(T, M, K)); B = KI.allocate(d, T, (K, N)); copyto!(B, rand(T, K, N))
    C = KI.allocate(d, Float32, (M, N))
    c = MantleBLAS.choose(Mantle.caps(d), M, N, K, T, T; ranking)
    r = slope_ms(() -> MantleBLAS.gemm!(C, A, B; ranking), () -> KI.synchronize(d))
    (MantleBLAS.bm(c), MantleBLAS.bn(c), MantleBLAS.bk(c), MantleBLAS.isexact(c), round(tflops(M, N, K, r.med); digits = 1))
end
