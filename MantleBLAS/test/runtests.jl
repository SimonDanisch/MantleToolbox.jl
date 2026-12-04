using Test, LinearAlgebra, MantleBLAS, Mantle
import KernelInterface as KI
using MantleBLAS: Config, FMA, Coop, launch, choose, bm, bn, bk, smem_bytes, wgsize, legal

"""`C = α A B + β C + bias` on `d` with `cfg` (or the selector's choice), its error relative
to a Float64 reference."""
function gemmerr(d, cfg, M, K, N; tA = false, tB = false, α = 1f0, β = 0f0, Ta = Float32, Tc = Float32, bias = false)
    Ah = rand(Ta, tA ? (K, M) : (M, K)) .- Ta(0.5); Bh = rand(Ta, tB ? (N, K) : (K, N)) .- Ta(0.5)
    Ch = rand(Tc, M, N) .- Tc(0.5); bh = rand(Float32, M)
    Ad = KI.allocate(d, Ta, size(Ah)); copyto!(Ad, Ah); Bd = KI.allocate(d, Ta, size(Bh)); copyto!(Bd, Bh)
    Cd = KI.allocate(d, Tc, (M, N)); copyto!(Cd, Ch)
    bd = bias ? (x = KI.allocate(d, Float32, (M,)); copyto!(x, bh); x) : nothing
    A = tA ? transpose(Ad) : Ad; B = tB ? transpose(Bd) : Bd
    if cfg === nothing
        gemm!(Cd, A, B; α, β, bias = bd)
    else
        Mantle.runlaunches!(d, [launch(cfg, Cd, A, B; α, β, bias = bd)])
    end
    KI.synchronize(d)
    ref = α .* (Float64.(tA ? Ah' : Ah) * Float64.(tB ? Bh' : Bh)) .+ β .* Float64.(Ch) .+ (bias ? Float64.(bh) : 0.0)
    maximum(abs.(Float64.(Array(Cd)) .- ref)) / maximum(abs.(ref))
end

fits(d, cfg, T) = (c = Mantle.caps(d); smem_bytes(cfg) <= c.sharedbudget && wgsize(cfg) <= c.workgrouplimit && legal(cfg, T))
cfg(AT, STM, STN, WM, WN, KA, PAD, EXACT, ST) = Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,8,Int32,ST}

const FMA_CFGS = [cfg(FMA{2,2},2,2,2,2,4,(1,1),true,1), cfg(FMA{2,2},2,2,2,2,4,(1,1),false,1),
                  cfg(FMA{4,4},2,2,2,2,8,(1,1),true,1), cfg(FMA{2,2},2,2,2,2,4,(1,1),true,2)]
const COOP_CFGS = [cfg(Coop,4,4,2,2,2,(2,2),true,1), cfg(Coop,4,4,2,2,1,(2,6),true,2),
                   cfg(Coop,4,4,2,2,2,(2,2),false,1), cfg(Coop,2,4,2,2,2,(2,2),true,1)]

function blastests(d)
    caps = Mantle.caps(d)
    @testset "FMA atom" begin
        for c in FMA_CFGS
            fits(d, c, Float32) || continue
            M, N, K = 2bm(c), 2bn(c), 3bk(c)
            @test gemmerr(d, c, M, K, N) < 1e-5
            @test gemmerr(d, c, M, K, N; bias = true, α = 0.5f0) < 1e-5
            if !c.parameters[8]   # guarded: ragged extents, transposes, β
                @test gemmerr(d, c, 193, 97, 257) < 1e-5
                @test gemmerr(d, c, 384, 64, 384; tA = true, tB = true, α = 1.5f0, β = -0.5f0) < 1e-5
                @test gemmerr(d, c, 300, 130, 200; Ta = Float16, Tc = Float16) < 2e-3
            end
        end
    end
    # cooperative matrices: only where the selector would use them
    if MantleBLAS.atomfor(caps, Float16, Float16) === Coop
        @testset "cooperative-matrix atom" begin
            for c in COOP_CFGS
                fits(d, c, Float16) || continue
                M, N, K = 2bm(c), 2bn(c), 3bk(c)
                @test gemmerr(d, c, M, K, N; Ta = Float16) < 1e-5
                @test gemmerr(d, c, M, K, N; Ta = Float16, Tc = Float16, bias = true, α = 0.5f0) < 2e-3
                if !c.parameters[8]
                    @test gemmerr(d, c, 576, 2304, 4096; Ta = Float16) < 1e-4
                    @test gemmerr(d, c, 300, 130, 200; Ta = Float16, β = 0.25f0) < 1e-5
                    @test gemmerr(d, c, 256, 200, 256; Ta = Float16, tA = true, tB = true) < 1e-5
                end
            end
        end
    end
    @testset "selection" begin
        @test gemmerr(d, nothing, 512, 256, 512) < 1e-5
        @test gemmerr(d, nothing, 193, 97, 257; β = 0.5f0) < 1e-5
        @test gemmerr(d, nothing, 576, 2304, 1024; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 129, 33, 65; Ta = Float16, Tc = Float16, bias = true) < 2e-3
    end
    @testset "split K" begin
        # few output tiles, long K: the selector splits K into fp32 partial planes
        @test gemmerr(d, nothing, 1024, 4096, 64) < 1e-5
        @test gemmerr(d, nothing, 1000, 3000, 40; α = 0.5f0, β = -1f0, bias = true) < 1e-5
        @test gemmerr(d, nothing, 1024, 4096, 64; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 1000, 3000, 40; Ta = Float16, Tc = Float16, β = 0.5f0) < 2e-3
    end
    @testset "matrix-vector" begin
        @test gemmerr(d, nothing, 4096, 4096, 1) < 1e-5
        @test gemmerr(d, nothing, 1000, 777, 1; α = 2f0, β = 0.5f0, bias = true) < 1e-5
        @test gemmerr(d, nothing, 2048, 1500, 1; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 1000, 300, 1; Ta = Float16, Tc = Float16, bias = true) < 2e-3
        @test gemmerr(d, nothing, 1001, 300, 1) < 1e-5            # column stride not 16 bytes: GEMM path
        @test gemmerr(d, nothing, 300, 1000, 1; tA = true) < 1e-5 # row-major A: GEMM path
    end
end

# Every Vulkan device this machine has, by the index `Mantle.devices()` gives it; one
# outer testset so a failing device does not skip the rest.
@testset "MantleBLAS" begin
    @testset "$(Mantle.devicename(d))" for d in [Mantle.Device(info.index) for info in Mantle.devices()]
        blastests(d)
    end
end
