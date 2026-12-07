module TuningCandidateTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
const MB = MantleBLAS

shape(ab, acc, M, N, K) = Mantle.MatrixShape(ab, acc, M, N, K, Mantle.SubgroupScope())

# The matrix shapes of an RTX 3070 Laptop GPU's Vulkan driver (621.47): fixed fp16 and
# int8 shapes and VK_NV_cooperative_matrix2's flexible dimensions up to `maxdim`.
function flexiblecaps(maxdim)
    table = [shape(ab, acc, M, N, K) for (ab, acc) in ((Float16,Float16), (Float16,Float32))
             for (M, N, K) in ((16,16,16), (16,8,16), (16,8,8))]
    append!(table, [shape(ab, acc, 16, N, 32) for (ab, acc) in ((UInt8,UInt32), (Int8,Int32)) for N in (16,8)])
    ranges = [Mantle.Shaders.MatrixShapeRange(shape(ab, acc, 16, 16, K), maxdim)
              for (ab, acc, K) in ((Float16,Float16,16), (Float16,Float32,16), (UInt8,UInt32,32), (Int8,Int32,32))]
    Mantle.DeviceCaps(true, 16, 32, 32, 49152, 1024, 40, 48, NTuple{4,Int}[], table, ranges)
end

const SHAPES = ((1024,1024,1024), (4096,4096,4096), (2048,1024,1024), (4096,64,512),
                (1000,3000,40), (129,33,65), (512,512,512))

function cpu()
    caps = flexiblecaps(1024)
    fixed = Mantle.DeviceCaps(caps; shape_ranges=Mantle.Shaders.MatrixShapeRange[])
    bound = 6 * 3 * 2   # tiles * depths * policies
    ringbound = 3 * 3 * 1   # tiles * depths * stages tuned
    @testset "flexible dimensions give a bounded candidate set" begin
        for (m,n,k) in SHAPES
            flexible = MB.flexiblecandidates(caps, m, n, k, Float16, Float16)
            @test length(flexible) <= bound
            # Independent of how large the range is, once it holds the 64x64 subgroup tile.
            for maxdim in (64, 4096, 2^20)
                @test MB.flexiblecandidates(flexiblecaps(maxdim), m, n, k, Float16, Float16) == flexible
            end
            @test all(c -> MB.params(c).STM == MB.params(c).STN == 1, flexible)
            @test all(c -> MB.fitsdevice(c, caps, Float16) && MB.legal(c, Float16), flexible)
            # Exact tiles only where they divide the problem; ragged problems get guarded ones.
            @test all(c -> !MB.isexact(c) || m % MB.bm(c) == n % MB.bn(c) == k % MB.bk(c) == 0, flexible)
            # No block pads a dimension by half a block or more.
            @test all(c -> 2(cld(n, MB.bn(c)) * MB.bn(c) - n) < MB.bn(c), flexible)
            @test isempty(MB.flexiblecandidates(fixed, m, n, k, Float16, Float16))
            @test isempty(MB.flexiblecandidates(caps, m, n, k, Float32, Float32))
            # The table shapes, the default and the reference plans keep their candidates,
            # but for guarded tiles whose blocks divide the problem (their exact twins stay).
            available = MB.tuningcandidates(caps, m, n, k, Float16, Float16, Float32)
            table = MB.tuningcandidates(fixed, Float16, Float16)
            divides(c) = m % MB.bm(c) == n % MB.bn(c) == k % MB.bk(c) == 0
            @test issubset(filter(c -> MB.isexact(c) || !divides(c), table), available)
            @test !any(c -> c isa Type && !MB.isexact(c) && divides(c), available)
            @test MB.choose(caps, m, n, k, Float16, Float16; Tc=Float32) in available
            @test issubset(MB.reference_candidates(), available)
            @test length(available) <= length(table) + 1 + bound + ringbound + length(MB.reference_candidates())
        end
        # The table candidates come from the fp16 table entries only: the int8 entries'
        # 16x16x32 extents, legal for fp16 through the range, added 417 more.
        @test MB.tuningcandidates(caps, Float16, Float16) == MB.tuningcandidates(fixed, Float16, Float16)
        @test !any(c -> c isa Type && !(MB.atomof(c) in (MB.Coop, MB.Cooperative{16,8,16}, MB.Cooperative{16,8,8})),
                   MB.tuningcandidates(caps, Float16, Float16))
        # 7496 candidates on the device before, from 27 tiled flexible instruction shapes.
        @test length(MB.tuningcandidates(caps, 1024, 1024, 1024, Float16, Float16, Float32)) < 900
        flexible = MB.flexiblecandidates(caps, 1024, 1024, 1024, Float16, Float16)
        tiles = Set((MB.bm(c), MB.bn(c), MB.wgsize(c)) for c in flexible)
        @test tiles == Set(((256,128,256), (128,256,256), (128,128,128), (128,64,128), (64,128,128), (64,64,128)))
        # The fastest 1024^3 kernels measured on the RTX 3070 Laptop stay reachable: the
        # fixed-shape tuning winner and the two-buffer 128x128 tile of 64x64 subgroup tiles.
        available = MB.tuningcandidates(caps, 1024, 1024, 1024, Float16, Float16, Float32)
        @test MB.Config{MB.Coop,2,4,4,2,1,(2,6),true,8,Int32,1} in available
        @test MB.Config{MB.Cooperative{64,64,16},1,1,2,2,1,(1,1),true,8,Int32,MB.Pipeline{2,true,false}} in available
        @test MB.Config{MB.Cooperative{64,64,16},1,1,4,2,2,(1,1),true,8,Int32,MB.Pipeline{1,true,true}} in available
        ragged = MB.flexiblecandidates(caps, 509, 251, 191, Float16, Float16)
        @test !isempty(ragged) && all(c -> !MB.isexact(c), ragged)
        # A narrow product keeps only blocks at most as wide as its 64 columns.
        @test all(c -> MB.bn(c) == 64, MB.flexiblecandidates(caps, 4096, 64, 512, Float16, Float16))
        # Shared memory and workgroup limits prune the set.
        small = Mantle.DeviceCaps(caps; sharedbudget=16384, workgrouplimit=128)
        reduced = MB.flexiblecandidates(small, 1024, 1024, 1024, Float16, Float16)
        @test !isempty(reduced) && all(c -> MB.smem_bytes(c) <= 16384 && MB.wgsize(c) <= 128, reduced)
    end
    @testset "shared rings for the block tiles vendor libraries use" begin
        ringbound = 3 * 3 * 1
        for (m,n,k) in SHAPES
            rings = MB.ringcandidates(caps, m, n, k, Float16, Float16)
            @test length(rings) <= ringbound
            # Exact tiles of a ring lowered from the pipeline schedule, within the device.
            @test all(c -> MB.isexact(c) && m % MB.bm(c) == n % MB.bn(c) == k % MB.bk(c) == 0, rings)
            # The tuner tries two stages; deeper rings are only reachable explicitly.
            @test all(c -> MB.params(c).ST == 2 && MB.prefetch_staging(c), rings)
            @test all(c -> MB.fitsdevice(c, caps, Float16) && MB.legal(c, Float16), rings)
            @test issubset(rings, MB.tuningcandidates(caps, m, n, k, Float16, Float16, Float32))
            @test isempty(MB.ringcandidates(fixed, m, n, k, Float16, Float16))
        end
        rings = MB.ringcandidates(caps, 1024, 1024, 1024, Float16, Float16; stages=(2,3,4))
        @test length(rings) <= 3 * 3 * 3
        ring(WM, WN, KA, pad, n) = MB.Config{MB.Cooperative{64,64,16},1,1,WM,WN,KA,pad,true,8,Int32,MB.Pipeline{n,true,true}}
        # cuBLAS's tiles in 48 KB: 128x128x32 in three stages only without row padding,
        # 256x128 in three stages at K 16; 256x128x32 fits no third stage.
        @test ring(2, 2, 2, (0,0), 3) in rings && !(ring(2, 2, 2, (1,1), 3) in rings)
        @test ring(4, 2, 1, (1,1), 3) in rings
        @test !any(c -> MB.bm(c) == 256 && MB.bk(c) == 32 && MB.params(c).ST >= 3, rings)
        @test all(c -> MB.smem_bytes(c) <= 49152, rings)
    end
end

# Every flexible candidate computes the product, through the public ranking path.
function gpu(d)
    caps = Mantle.caps(d)
    m, n, k = 512, 256, 192
    flexible = MB.flexiblecandidates(caps, m, n, k, Float16, Float16)
    # Ragged in every dimension; the guarded tiles carry output scratch.
    ragged = MB.flexiblecandidates(caps, m - 3, n - 5, k - 1, Float16, Float16)
    @testset "flexible-dimension tuning candidates" begin
        fp16ranges = filter(r -> r.granularity.ab === Float16 && r.granularity.acc === Float32, caps.shape_ranges)
        @test isempty(flexible) == (!caps.coopmat || isempty(fp16ranges))
        @test all(c -> !MB.isexact(c), ragged)
        for (M, N, K, pool) in ((m, n, k, flexible), (m - 3, n - 5, k - 1, ragged)), c in pool
            Ah = rand(Float16, M, K) .- Float16(0.5); Bh = rand(Float16, K, N) .- Float16(0.5)
            A = Mantle.devicearray(d, Ah); B = Mantle.devicearray(d, Bh)
            C = Mantle.devicearray(d, fill(7f0, M, N))
            gemm!(C, A, B; ranking=(ExecutionChoice(c, 1),)); KI.synchronize(d)
            @test Array(C) ≈ Float32.(Ah) * Float32.(Bh) rtol=1e-5
        end
    end
end

end
