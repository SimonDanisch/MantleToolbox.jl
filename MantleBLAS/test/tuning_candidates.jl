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

# Flexible matrix dimensions made every multiple of the granularity up to its maximum legal:
# tiling each of 27 such shapes like a table shape gave 7281 tuning choices at 1024^3 on an
# RTX 3070 Laptop, aborted after 80 minutes. The derivation adds one flexible atom, the one
# covering the default's subgroup tiles, to its five seed tiles; each in two pipelines, two
# operation orders and four workgroup orders: at most 96 plans.
function cpu()
    caps = flexiblecaps(1024)
    fixed = Mantle.DeviceCaps(caps; shape_ranges=Mantle.Shaders.MatrixShapeRange[])
    @testset "the derived tuning set is a few plans, flexible atoms among them" begin
        for (m, n, k) in SHAPES
            op = MB.GemmOperation(m, n, k, Float16, Float16, Float32, (:r, :k), false)
            plans = MB.derive(op, caps)
            @test 1 <= length(plans) <= 96
            # Independent of how large the range is, once it holds the subgroup tiles.
            for maxdim in (64, 4096, 2^20)
                @test MB.derive(op, flexiblecaps(maxdim)) == plans
            end
            tiles = map(MB.plan_tile, plans)
            flexible = filter(t -> MB.params(t).STM == MB.params(t).STN == 1 && MB.atom_m(MB.atomof(t)) > 16, tiles)
            @test isempty(MB.derive(op, fixed) ∩ filter(p -> MB.plan_tile(p) in flexible, plans))
            # The table shapes: the fp16 entries only; the int8 entries' 16x16x32 extents,
            # legal for fp16 through the range, are no fp16 instruction.
            @test all(t -> MB.atomof(t) in (MB.Coop, MB.Cooperative{16,8,16}, MB.Cooperative{16,8,8}) || t in flexible, tiles)
            # Exact tiles only where they divide the problem; ragged problems get guarded ones.
            @test all(t -> !MB.isexact(t) || m % MB.bm(t) == n % MB.bn(t) == k % MB.bk(t) == 0, tiles)
            @test all(p -> MB.shared_bytes(p) <= caps.sharedbudget && MB.wgsize(MB.plan_tile(p)) <= caps.workgrouplimit, plans)
        end
        # Shared memory and workgroup limits prune the set: no plan past them.
        small = Mantle.DeviceCaps(caps; sharedbudget=16384, workgrouplimit=128)
        reduced = MB.derive(MB.GemmOperation(1024, 1024, 1024, Float16, Float16, Float32, (:r, :k), false), small)
        @test !isempty(reduced) && all(p -> MB.shared_bytes(p) <= 16384 && MB.wgsize(MB.plan_tile(p)) <= 128, reduced)
    end
    @testset "staged matrix candidates keep their workgroup order at depth zero" begin
        staged = Mantle.DeviceCaps(true, 16, 64, 64, 65536, 64, 0, 0)
        for n in (4096, 3958)
            op = MB.GemmOperation(8192, n, 1536, Float16, Float16, Float16, (:r, :k), false)
            candidates = MB.staged_matrix_specs(op, staged; alternatives = true)
            @test any(candidates) do spec
                tile = spec.tile
                (MB.bm(tile), MB.bn(tile), MB.bk(tile)) == (32, 32, 32) &&
                    MB.pipeline_params(spec.pipeline).depth == 0 &&
                    MB.traversal_params(spec.traversal).group == 4
            end
        end
    end
    @testset "staged matrix tuning offers both output-axis distributions" begin
        staged = Mantle.DeviceCaps(true, 16, 64, 64, 65536, 64, 0, 0)
        op = MB.GemmOperation(24576, 4096, 4096, Float16, Float16, Float16, (:r, :k), false)
        default = only(MB.staged_matrix_specs(op, staged))
        candidates = MB.staged_matrix_specs(op, staged; alternatives = true)
        @test first(candidates) == default
        tiles = Set((MB.bm(spec.tile), MB.bn(spec.tile), MB.bk(spec.tile)) for spec in candidates
                    if MB.isexact(spec.tile) && MB.fits(spec, staged))
        @test (32, 64, 32) in tiles
        @test (64, 32, 32) in tiles
    end
end

# Every derived plan computes the product, through the public ranking path.
function gpu(d)
    caps = Mantle.caps(d)
    @testset "derived tuning plans" begin
        for (M, N, K) in ((512, 256, 192), (509, 251, 191)), T in (Float16, Float32)
            plans = MB.derive(MB.GemmOperation(M, N, K, T, T, Float32, (:r, :k), false), caps)
            Ah = rand(T, M, K) .- T(0.5); Bh = rand(T, K, N) .- T(0.5)
            A = Mantle.devicearray(d, Ah); B = Mantle.devicearray(d, Bh)
            for p in plans
                C = Mantle.devicearray(d, fill(7f0, M, N))
                gemm!(C, A, B; ranking=(ExecutionChoice(p, 1),)); KI.synchronize(d)
                @test Array(C) ≈ Float32.(Ah) * Float32.(Bh) rtol=1e-5
            end
        end
    end
end

end
