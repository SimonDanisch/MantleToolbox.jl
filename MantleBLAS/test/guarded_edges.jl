module GuardedEdgeTests
using Test, Random, Mantle
import KernelInterface as KI
import MantleBLAS as MB

# Guarded (EXACT=false) tiles at the edges of C: copies predicated on the operand's residue
# without a branch, and an epilogue that stores an edge tile in one rolled loop.

"""An operand in memory that only its elements may be read from: every read is checked
against them, `@inbounds` or not."""
struct OperandMemory{T} <: AbstractVector{T}
    data::Vector{T}
    element::BitVector
end
Base.size(x::OperandMemory) = size(x.data)
function Base.getindex(x::OperandMemory, i::Int)
    x.element[i] || throw(ArgumentError("read of memory index $i outside the operand"))
    x.data[i]
end
"`rows` x `k` elements from one-based `offset` on, `(xr, xk)` apart, in memory that ends at the last."
function operand_memory(rng, ::Type{T}, rows, k, offset, (xr, xk)) where {T}
    last = offset + (rows - 1) * xr + (k - 1) * xk
    element = falses(last)
    for r in 0:rows-1, c in 0:k-1
        element[offset + r * xr + c * xk] = true
    end
    OperandMemory(T.(rand(rng, Float32, last) .+ 1f0), element)
end

# The value a guarded copy fetches for tile element (r, k) of a tile at (r0, kf).
expected(X, xo, (xr, xk), (r0, kf), (RT, K), r, k) =
    r0 + r < RT && kf + k < K ? X.data[xo + (r0 + r) * xr + (kf + k) * xk] : zero(eltype(X))

const NAMES = Dict(:A => (:A, :ao, :ar, :ac, :tm, :M), :B => (:B, :bo, :bc, :br, :tn, :N))

"""The guarded Config staging of operand `op` for every lane, evaluated on the CPU: the
fetched elements and the ones expected at the coordinates its setup computes."""
function config_guarded(cfg, op, X, xo, strides, origin, extent)
    I = MB.params(cfg).I; vd = MB.vecdim(cfg, Val(op))
    (; setup, fetches) = MB.staging(cfg, op, vd, :guarded, eltype(X), MB.BlockBase{Int32}())
    reps = length(fetches)
    vals = [Symbol(op, :guarded, :v, rep) for rep in 0:reps-1]
    coords = [x for rep in 0:reps-1 for x in (Symbol(op, :guarded, :rr, rep), Symbol(op, :guarded, :kk, rep))]
    s, sxo, sr, sk, so, st = NAMES[op]
    f = Core.eval(MB, :(($s, $sxo, $sr, $sk, $so, $st, K, kf, tid) -> begin
        $setup
        $(fetches...)
        (($(vals...),), ($(coords...),))
    end))
    got = eltype(X)[]; want = eltype(X)[]
    for tid in 0:MB.wgsize(cfg)-1
        v, c = Base.invokelatest(f, X, I(xo), I.(strides)..., I(origin[1]), I(extent[1]), I(extent[2]), I(origin[2]), I(tid))
        for rep in 0:reps-1
            values = stage_elements(eltype(X), v[rep+1])
            for j in 0:length(values)-1
                push!(got, values[j+1])
                r, k = c[2rep+1] + (vd === :r ? j : 0), c[2rep+2] + (vd === :k ? j : 0)
                push!(want, expected(X, xo, strides, origin, extent, r, k))
            end
        end
    end
    got, want
end

"A shared vector's elements: four staged values, or eight halves packed two per word."
stage_elements(::Type{T}, v::NTuple{4,VecElement{T}}) where {T} = [x.value for x in v]
stage_elements(::Type{Float16}, v::NTuple{4,VecElement{UInt32}}) =
    [reinterpret(Float16, UInt16((w.value >> s) & 0xffff)) for w in v for s in (0, 16)]

"The same for a plan's guarded copy program, at the coordinates its copy map names."
function plan_guarded(p, op, X, xo, strides, origin, extent)
    cfg = MB.plan_config(p); I = MB.params(cfg).I
    copy = op === :A ? p.copy_a : p.copy_b
    (; setup, fetches) = MB.planned_copy_program(p, op, :r, :guarded, eltype(X), MB.BlockBase{Int64}(), Int64)
    chunk = min(MB.copy_width(copy), MB.sharedwidth(cfg)); W = MB.copy_width(copy) ÷ chunk
    reps = length(fetches)
    names = [Symbol(op, :guarded, :planv, rep, :_, w) for rep in 0:reps-1 for w in 0:W-1]
    s, sxo, sr, sk, so, st = NAMES[op]
    f = Core.eval(MB, :(($s, $sxo, $sr, $sk, $so, $st, K, kf, tid) -> begin
        $setup
        $(fetches...)
        ($(names...),)
    end))
    got = eltype(X)[]; want = eltype(X)[]
    for tid in 0:MB.wgsize(cfg)-1
        v = Base.invokelatest(f, X, I(xo), I.(strides)..., I(origin[1]), I(extent[1]), I(extent[2]), I(origin[2]), I(tid))
        for rep in 0:reps-1, w in 0:W-1, j in 0:chunk-1
            push!(got, MB.shared_element(v[rep * W + w + 1], j))
            push!(want, expected(X, xo, strides, origin, extent, copy.map(tid, w * chunk + j, rep)...))
        end
    end
    got, want
end

lavaarr(T) = Mantle.Lava.LavaDeviceArray{T,2}
"The argument types of a launch with these operand types and copy flags."
kernelargs(; Ta=Float32, Tc=Float32, va=false, vb=false) =
    Tuple{lavaarr(Tc),lavaarr(Ta),lavaarr(Ta),Nothing,typeof(identity),Val{:r},Val{:k},Val{va},Val{vb},Val{false},Val{false},
          ntuple(_ -> Int32, 14)...,MB.UnitScale,Float32}

"""Lava's uncached compile of `kern`: its seconds and the CFG of `main` in the module Lava
hands to its structurization (`LAVA_DEBUG_PASSES`'s `lava_ir_3_pre_structurize.ll`)."""
function structurization_input(kern, tt, group)
    L = Mantle.Lava; LLVM = L.LLVM
    mktempdir() do dir
        job = L.lava_kernel_job(kern, tt; workgroup_size=(group, 1, 1))
        seconds = withenv("LAVA_DEBUG_PASSES" => "1", "LAVA_DEBUG_DIR" => dir, "LAVA_DUMP_KERNELS_DIR" => dir) do
            @elapsed L.lava_compile_gpu_from_job(job)
        end
        LLVM.Context() do ctx
            mod = parse(LLVM.Module, read(joinpath(dir, "lava_ir_3_pre_structurize.ll"), String))
            blocks = collect(LLVM.blocks(LLVM.functions(mod)["main"]))
            branches = count(b -> (t = LLVM.terminator(b); t isa LLVM.BrInst && LLVM.isconditional(t)), blocks)
            phis = count(i -> i isa LLVM.PHIInst, (i for b in blocks for i in LLVM.instructions(b)))
            (; seconds, blocks = length(blocks), branches, phis)
        end
    end
end

const OUTER = MB.Config{MB.OuterProduct{8,4,8,8},2,2,2,2,8,(1,1),false,8,Int32,1}
const GUARDED = (MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1},
                 MB.Config{MB.OuterFMA{4,4},2,2,2,2,8,(1,1),false,8,Int32,1},
                 MB.Config{MB.OuterProduct{4,8,8,4},2,2,2,2,16,(1,1),false,8,Int32,MB.Pipeline{1,false,true}})

function cpu()
    @testset "predicated loads read only operand elements" begin
        rng = MersenneTwister(5)
        X = operand_memory(rng, Float32, 4, 5, 3, (1, 6))
        source = MB.operand_source((8, 8))
        for (r0, kf) in ((0, 0), (2, 3), (3, 4)), r in 0:5, k in 0:5
            origin = 3 + r0 + 6kf
            residue = (Int32(4 - r0), Int32(5 - kf))
            v = MB.predicated_load(Float32, X, origin, source, (Int32(r), Int32(k)), residue, (1, 6))
            @test v === expected(X, 3, (1, 6), (r0, kf), (4, 5), r, k)
        end
        @test MB.elem_less((Int32(1), Int32(2)), (Int32(2), Int32(3)))
        @test !MB.elem_less((Int32(1), Int32(3)), (Int32(2), Int32(3)))
    end
    @testset "guarded copies at residues of one and more" begin
        rng = MersenneTwister(11)
        # Tiles at (r0, kf) of an operand with RT rows and K columns: one row or column
        # left, a ragged edge, a whole tile; rows or K contiguous, padded apart.
        function residues(f, T, R, BK)
            for (r0, kf, left) in ((R, 2BK, (1, 1)), (0, 0, (1, BK + 2)), (R, BK, (R + 3, 1)), (2R, 0, (R - 3, BK - 1)), (0, BK, (R, BK))),
                contiguous in (:r, :k)
                RT, K = r0 + left[1], kf + left[2]
                strides = contiguous === :r ? (1, RT + 3) : (K + 2, 1)
                f(operand_memory(rng, T, RT, K, 5, strides), strides, (r0, kf), (RT, K))
            end
        end
        for cfg in GUARDED, op in (:A, :B)
            @test MB.legal(cfg, Float32)
            plans = (MB.GemmPlan(cfg; input_types=(Float32, Float32)),
                     MB.GemmPlan(cfg; input_types=(Float32, Float32), copy_order=(:k, :r)))
            residues(Float32, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg)) do X, strides, origin, extent
                got, want = config_guarded(cfg, op, X, 5, strides, origin, extent)
                @test got == want
                for p in plans
                    got, want = plan_guarded(p, op, X, 5, strides, origin, extent)
                    @test got == want
                end
            end
        end
        # A guarded fp16 tile whose shared vectors pack eight halves into four words.
        packed = MB.Config{MB.Cooperative{16,16,16},2,4,2,2,4,(1,1),false,8,Int32,MB.Pipeline{1,true,true}}
        @test MB.packed_staging(packed) && MB.sharedwidth(packed) == 8
        for op in (:A, :B)
            residues(Float16, op === :A ? MB.bm(packed) : MB.bn(packed), MB.bk(packed)) do X, strides, origin, extent
                got, want = config_guarded(packed, op, X, 5, strides, origin, extent)
                @test got == want
            end
        end
        # The guarded reference recipes: four halves per copy, or eight packed in pairs.
        for p in (MB.reference_plan(depth=16, stagger=0, exact=false), MB.reference_plan(depth=32, stagger=0, exact=false)),
            op in (:A, :B)
            cfg = MB.plan_config(p)
            residues(Float16, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg)) do X, strides, origin, extent
                got, want = plan_guarded(p, op, X, 5, strides, origin, extent)
                @test got == want
            end
        end
    end
    @testset "guarded tiles compile without per-element branches" begin
        # Before predicated copies and the rolled edge epilogue (2026-12-07, LLVM 18):
        # the register tile entered structurization with 1123 blocks, 552 conditional
        # branches and 5129 phis, and Lava took 182 s (178 s of them in StructurizeCFG);
        # the Coop tile with 1519 blocks and 760 branches.
        outer = structurization_input(MB.GemmKernel{OUTER,true,false,Int64}(), kernelargs(va=true), MB.wgsize(OUTER))
        @test outer.blocks <= 200
        @test outer.branches <= 100
        @test outer.phis <= 1500
        @test outer.seconds < 60
        coop = MB.Config{MB.Coop,4,4,2,2,2,(2,2),false,8,Int32,1}
        matrix = structurization_input(MB.GemmKernel{coop,true,true,Int64}(), kernelargs(Ta=Float16, va=true, vb=true), MB.wgsize(coop))
        @test matrix.blocks <= 800
        @test matrix.branches <= 400
        @test matrix.seconds < 60
    end
    @testset "tuning leaves out guarded twins of exactly tiled problems" begin
        caps = Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
        divides(c, m, n, k) = m % MB.bm(c) == n % MB.bn(c) == k % MB.bk(c) == 0
        for T in (Float32, Float16), (m, n, k) in ((512, 512, 512), (1024, 1024, 1024), (509, 251, 191))
            available = MB.tuningcandidates(caps, m, n, k, T, T, T)
            configs = filter(c -> c isa Type, available)
            @test !any(c -> !MB.isexact(c) && divides(c, m, n, k), configs)
            @test MB.choose(caps, m, n, k, T, T; Tc=T) in available
            # A guarded tile stays where its blocks do not divide the problem.
            m == 509 && @test any(c -> !MB.isexact(c), configs)
        end
    end
end

function gpu(d, checkcase)
    @testset "guarded register tiles at 0, 1 and ragged extents $(typeof(d))" begin
        for cfg in GUARDED
            MB.fitsdevice(cfg, Mantle.caps(d), Float32) || (@test_skip MB.fitsdevice(cfg, Mantle.caps(d), Float32); continue)
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            for shape in ((m - 3, n + 5, 2k + 1), (1, 1, 1), (1, n + 1, k - 1), (m + 1, 1, 3), (2, 3, 0), (0, n, k), (m, 0, k))
                checkcase(d, cfg, shape; input=Float32, α=0.75f0, β=0.25f0, bias=true, offset=true)
            end
            checkcase(d, cfg, (m + 7, n - 1, 3k + 2); input=Float32, ta=true, tb=true, splits=3)
        end
    end
    @testset "tune prints one line per compiled candidate $(typeof(d))" begin
        cfg = first(GUARDED)
        if MB.fitsdevice(cfg, Mantle.caps(d), Float32)
            A = KI.allocate(d, Float32, (67, 35)); copyto!(A, rand(Float32, 67, 35))
            B = KI.allocate(d, Float32, (35, 71)); copyto!(B, rand(Float32, 35, 71))
            C = KI.allocate(d, Float32, (67, 71))
            lines(verbose) = mktemp() do path, io
                result = redirect_stdout(() -> MB.tune(C, A, B; configs=(cfg,), rounds=1, target_seconds=0.001, verbose), io)
                close(io)
                result, readlines(path)
            end
            result, printed = lines(true)
            n = length(result.ranking)
            @test length(printed) == n
            @test all(i -> startswith(printed[i], "tune: compiled candidate $i/$n in "), 1:n)
            @test all(l -> endswith(l, " s elapsed"), printed)
            @test isempty(last(lines(false)))
        else
            @test_skip MB.fitsdevice(cfg, Mantle.caps(d), Float32)
        end
    end
    nothing
end

end
