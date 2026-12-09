module GuardedEdgeTests
using Test, Random, Mantle, Shaders
import KernelInterface as KI
import MantleBLAS as MB

# Guarded (EXACT=false) tiles at the edges of C. Their copies lower per K block: shifted
# blocks of edge tiles read only inside the operand, the residue block past K reads zero
# through `Shaders.bounded_load`; edge tiles store through `Shaders.bounded_store!`.

"""Memory holding an operand from element `first` to its end: a read must fall in that
span, where a strided operand's gaps between its elements are; gaps hold NaN, so a gap
read where an element belongs shows."""
struct OperandMemory{T} <: AbstractVector{T}
    data::Vector{T}
    first::Int
end
Base.size(x::OperandMemory) = size(x.data)
function Base.getindex(x::OperandMemory, i::Int)
    x.first <= i <= length(x.data) || throw(ArgumentError("read of memory index $i outside the operand's span $(x.first):$(length(x.data))"))
    x.data[i]
end
"`rows` x `k` elements from one-based `offset` on, `(xr, xk)` apart; the memory ends at the last."
function operand_memory(rng, ::Type{T}, rows, k, offset, (xr, xk)) where {T}
    data = fill(T(NaN), offset + (rows - 1) * xr + (k - 1) * xk)
    for r in 0:rows-1, c in 0:k-1
        data[offset + r * xr + c * xk] = T(rand(rng, Float32) + 1f0)
    end
    OperandMemory(data, offset)
end

"""A device pointer into operand memory, for copy programs evaluated on the CPU: wide loads
and bounded loads through it read whole elements inside the operand's span."""
struct CheckedPointer{T}
    mem::OperandMemory{T}
    byte::Int
end
Base.pointer(x::OperandMemory{T}, i::Integer) where {T} = CheckedPointer{T}(x, (Int(i) - 1) * sizeof(T))
Base.:+(p::CheckedPointer{T}, n::Integer) where {T} = CheckedPointer{T}(p.mem, p.byte + Int(n))
function read_at(::Type{S}, p::CheckedPointer{T}) where {S,T}
    p.byte % sizeof(S) == 0 || error("a $(sizeof(S))-byte read at byte $(p.byte) is not aligned")
    i = p.byte ÷ sizeof(T) + 1
    only(reinterpret(S, [p.mem[j] for j in i:i+sizeof(S)÷sizeof(T)-1]))
end
MB.load16(p::CheckedPointer) = read_at(MB.U4, p)
MB.plan_load8(p::CheckedPointer) = read_at(MB.V4h, p)
# `Shaders.bounded_load`'s contract, checked: the region [p, p + limit) lies in the operand's
# span, an access below the limit ends within it, and one at or past it reads zero.
function Shaders.bounded_load(::Type{S}, p::CheckedPointer{T}, offset::UInt32, limit::UInt32) where {S,T}
    p.byte >= (p.mem.first - 1) * sizeof(T) || error("a bounded region starts before the operand")
    limit <= length(p.mem.data) * sizeof(T) - p.byte || error("a bounded region of $limit bytes passes the operand's end")
    offset < limit || return Shaders.zero_value(S)
    offset + sizeof(S) <= limit || error("an access at $offset straddles the limit $limit")
    read_at(S, p + offset)
end

"A shared vector's elements: four staged values, or eight halves packed two per word."
stage_elements(::Type{T}, v::NTuple{4,VecElement{T}}) where {T} = [x.value for x in v]
stage_elements(::Type{Float16}, v::NTuple{4,VecElement{UInt32}}) =
    [reinterpret(Float16, UInt16((w.value >> s) & 0xffff)) for w in v for s in (0, 16)]

"""The value a copy must fetch for tile element (r, k) of a block at (r0, kf) of an operand
with `extent` (RT, K) rows and K: the element; zero past K in a residue block; anything past
the operand's rows (`missing`), which reaches only C's dropped rows."""
function expected(X, xo, (xr, xk), (r0, kf), (RT, K), r, k)
    r0 + r < RT || return missing
    kf + k < K ? X.data[xo + (r0 + r) * xr + (kf + k) * xk] : zero(eltype(X))
end
matches(got, want) = all(((g, w),) -> w === missing || g === w, zip(got, want))

const NAMES = Dict(:A => (:A, :ao, :ar, :ac, :tm, :M), :B => (:B, :bo, :bc, :br, :tn, :N))
access_name(::MB.Shifted) = :shifted
access_name(::MB.Residue) = :residue

"""A plan's copy program of operand `op` for `access` blocks, evaluated on the CPU for every
lane: the fetched elements and the ones expected at the coordinates its copy map names."""
function plan_block(p, op, mode, access, X, xo, strides, origin, extent, address)
    cfg = MB.plan_config(p); I = MB.params(cfg).I
    copy = op === :A ? p.copy_a : p.copy_b
    (; setup, fetches) = MB.planned_copy_program(p, op, :r, mode, eltype(X), address, Int64, access)
    chunk = min(MB.copy_width(copy), MB.sharedwidth(cfg)); W = MB.copy_width(copy) ÷ chunk
    reps = length(fetches); tag = access_name(access)
    names = [Symbol(op, mode, tag, :planv, rep, :_, w) for rep in 0:reps-1 for w in 0:W-1]
    s, sxo, sr, sk, so, st = NAMES[op]
    f = Core.eval(MB, :(($s, $sxo, $sr, $sk, $so, $st, K, kf, tid) -> begin
        $setup
        $(fetches...)
        ($(names...),)
    end))
    got = Any[]; want = Any[]
    for tid in 0:MB.wgsize(cfg)-1
        v = Base.invokelatest(f, X, I(xo), I.(strides)..., I(origin[1]), I(extent[1]), I(extent[2]), I(origin[2]), I(tid))
        for rep in 0:reps-1, w in 0:W-1, j in 0:chunk-1
            push!(got, MB.shared_element(v[rep * W + w + 1], j))
            push!(want, expected(X, xo, strides, origin, extent, copy.map(tid, w * chunk + j, rep)...))
        end
    end
    got, want
end

"""Blocks at (r0, kf) of an operand with RT rows and K left from their origin (`left`), for
`access`: whole K blocks for a shifted one, a K tail for a residue one; one row or K value
left, a ragged edge, a tile inside. Strides along rows or K (`contiguous`), `pad` apart
beyond the extent, which a wide copy needs a multiple of its vector."""
function blocks(f, access, R, BK; pad=3, multiple=1)
    lefts = access isa MB.Shifted ?
        ((multiple, BK), (R - 3multiple, 2BK), (R + 3multiple, BK), (2multiple, 3BK)) :
        ((multiple, multiple), (R - 3multiple, BK - multiple), (R + 3multiple, multiple), (2multiple, BK - 2multiple))
    # A residue block has some K and less than a block: none where a block is one vector deep.
    for (r0, kf) in ((0, 0), (R, BK), (2R, 2BK)), left in filter(l -> 0 < l[2], lefts), contiguous in (:r, :k)
        RT, K = r0 + left[1], kf + left[2]
        strides = contiguous === :r ? (1, RT + pad) : (K + pad, 1)
        f(strides, (r0, kf), (RT, K), contiguous)
    end
end

const OUTER = MB.Config{MB.OuterProduct{8,4,8,8},2,2,2,2,8,(1,1),false,8,Int32,1}
const GUARDED = (MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1},
                 MB.Config{MB.OuterFMA{4,4},2,2,2,2,8,(1,1),false,8,Int32,1},
                 MB.Config{MB.OuterProduct{4,8,8,4},2,2,2,2,16,(1,1),false,8,Int32,MB.Pipeline{1,false,true}})
# Cooperative-matrix tiles: four halves per shared vector, and eight packed in pairs.
const COOPERATIVE = (MB.Config{MB.Coop,6,4,2,2,2,(2,2),false,8,Int32,1},
                     MB.Config{MB.Cooperative{16,16,16},2,4,2,2,4,(1,1),false,8,Int32,MB.Pipeline{1,true,true}})

function cpu()
    @testset "bounded loads and stores (the vocabulary's definition)" begin
        xs = Float32[1, 2, 3, 4, 5, 6, 7, 8]
        GC.@preserve xs begin
            p = pointer(xs)
            for (P, q) in ((Ptr{Float32}, p), (Core.LLVMPtr{Float32,0}, reinterpret(Core.LLVMPtr{Float32,0}, p)))
                @test Shaders.bounded_load(Float32, q, UInt32(8), UInt32(16)) === 3f0
                @test Shaders.bounded_load(Float32, q, UInt32(16), UInt32(16)) === 0f0
                @test Shaders.bounded_load(Float32, q, MB.OUTSIDE, UInt32(16)) === 0f0
                @test Shaders.bounded_load(Float32, q, UInt64(4), UInt64(8)) === 2f0
                @test Shaders.bounded_load(MB.U4, q, UInt32(16), UInt32(32)) === MB.U4(VecElement.(reinterpret(UInt32, xs[5:8])))
                @test Shaders.bounded_load(MB.U4, q, UInt32(16), UInt32(16)) === Shaders.zero_value(MB.U4)
            end
        end
        ys = zeros(Float32, 4)
        GC.@preserve ys begin
            p = pointer(ys)
            Shaders.bounded_store!(p, UInt32(4), UInt32(8), 5f0)
            Shaders.bounded_store!(p, UInt32(8), UInt32(8), 7f0)
            Shaders.bounded_store!(p, MB.OUTSIDE, UInt32(16), 9f0)
            Shaders.bounded_store!(reinterpret(Core.LLVMPtr{Float32,0}, p), UInt32(0), UInt32(8), 3f0)
        end
        @test ys == Float32[3, 5, 0, 0]
        @test Shaders.zero_value(MB.V4h) === ntuple(_ -> VecElement(Float16(0)), 4)
    end
    @testset "a residue limit cuts at 32 bits only past them" begin
        @test MB.residue_limit(Int64(3), Int64(2), Int64(1), Int64(10), 4) === UInt32((2 + 10 + 1) * 4)
        @test MB.residue_limit(Int64(2), Int64(2^30), Int64(1), Int64(4), 4) === typemax(UInt32)
        @test MB.residue_limit(Int32(3), Int32(2), Int32(1), Int32(10), 2) === UInt32((2 + 10 + 1) * 2)
    end
    @testset "edge blocks read inside the operand and zero past K" begin
        rng = MersenneTwister(11)
        address = MB.BlockBase{Int64}()
        for access in (MB.Shifted(), MB.Residue())
            # Element loads of register and cooperative-matrix tiles: the plans of Config launches
            # walking either dimension first, and the canonical plans. The 192-row Coop tile's
            # passes do not cover whole rows of blocks (its partition composes at run time).
            for cfg in (GUARDED..., COOPERATIVE...), op in (:A, :B)
                T = MB.atomof(cfg) <: MB.Cooperative ? Float16 : Float32
                plans = (MB.config_launch_plan(cfg, Val(:r), Val(:k), Val(false), Val(false), T, T),
                         MB.config_launch_plan(cfg, Val(:k), Val(:r), Val(false), Val(false), T, T),
                         MB.GemmPlan(cfg; input_types=(T, T)), MB.GemmPlan(cfg; input_types=(T, T), copy_order=(:k, :r)))
                blocks(access, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg)) do strides, origin, extent, _
                    X = operand_memory(rng, T, extent..., 5, strides)
                    for p in plans
                        @test matches(plan_block(p, op, :plain, access, X, 5, strides, origin, extent, address)...)
                    end
                end
            end
            # 16-byte loads along the operand's contiguous dimension, its extent along them
            # a multiple of the vector, as the host requires; both copy addresses.
            for cfg in (GUARDED..., COOPERATIVE...), op in (:A, :B), address in (MB.BlockBase{Int64}(), MB.UniformBase{Int64}())
                T = MB.atomof(cfg) <: MB.Cooperative ? Float16 : Float32; V = 16 ÷ sizeof(T)
                vd = MB.vecdim(cfg, Val(op))
                MB.staginglegal(cfg, op, V) || continue
                p = MB.config_launch_plan(cfg, Val(MB.vecdim(cfg, Val(:A))), Val(MB.vecdim(cfg, Val(:B))), Val(true), Val(true), T, T)
                blocks(access, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg); pad=V, multiple=V) do strides, origin, extent, contiguous
                    contiguous === vd || return
                    X = operand_memory(rng, T, extent..., 1 + V, strides)
                    @test matches(plan_block(p, op, :vec, access, X, 1 + V, strides, origin, extent, address)...)
                end
            end
            # The guarded reference recipes: four halves per copy, or eight packed in pairs.
            for p in (MB.reference_plan(depth=16, stagger=0, exact=false), MB.reference_plan(depth=32, stagger=0, exact=false)),
                op in (:A, :B), mode in (:plain, :vec)
                cfg = MB.plan_config(p); width = MB.copy_width(op === :A ? p.copy_a : p.copy_b)
                direction = MB.copy_access_metadata(op === :A ? p.copy_a : p.copy_b).direction
                blocks(access, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg); pad=width, multiple=mode === :vec ? width : 1) do strides, origin, extent, contiguous
                    mode === :vec && contiguous !== direction && return
                    X = operand_memory(rng, Float16, extent..., 1 + width, strides)
                    for address in (MB.BlockBase{Int64}(), MB.UniformBase{Int64}())
                        @test matches(plan_block(p, op, mode, access, X, 1 + width, strides, origin, extent, address)...)
                    end
                end
            end
        end
    end
    # 01153ac9 lowered every Config copy through the plan copy program, whose shifted blocks
    # clamped each fetch's offset in the loop and whose element copies evaluated every
    # element's coordinates on their own: the ragged default (a guarded 192-row tile) ran 18%
    # slower on gfx1151, an element-copied A 19% slower on RADV (2026-12-08). A shifted
    # block's rows are clamped once in its setup (Tensile's graShift) and fetched as interior
    # ones; an element is its repetition's base plus a constant (CuTe's value strides).
    @testset "shifted rows clamp in the setup, elements offset one base" begin
        cfg = MB.Config{MB.Coop,6,4,2,2,2,(2,2),false,8,Int32,1}
        p = MB.config_launch_plan(cfg, Val(:r), Val(:k), Val(true), Val(true), Float16, Float16)
        for op in (:A, :B), address in (MB.UniformBase{Int64}(), MB.BlockBase{Int64}())
            prog = MB.planned_copy_program(p, op, :r, :vec, Float16, address, Int64, MB.Shifted())
            @test occursin("min(", string(prog.setup)) && !occursin("min(", string(Expr(:block, prog.fetches...)))
            @test !occursin("bounded_load", string(Expr(:block, prog.fetches...)))
        end
        q = MB.config_launch_plan(cfg, Val(:k), Val(:r), Val(false), Val(false), Float16, Float16)
        for access in (MB.Interior(), MB.Shifted(), MB.Residue())
            prog = MB.planned_copy_program(q, :A, :k, :plain, Float16, MB.BlockBase{Int64}(), Int64, access)
            fetches = string(Expr(:block, prog.fetches...))
            @test occursin("planelement", fetches) && !occursin("Layout", fetches)
        end
    end
    @testset "an unguarded copy has only interior blocks" begin
        p = MB.GemmPlan(MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),true,8,Int32,1}; input_types=(Float32, Float32))
        @test MB.copy_bounds(p.copy_a) === MB.Unguarded()
        @test_throws MB.UnsupportedPlan MB.planned_copy_program(p, :A, :r, :plain, Float32, MB.BlockBase{Int64}(), Int64, MB.Residue())
        @test MB.copy_bounds(MB.GemmPlan(first(GUARDED); input_types=(Float32, Float32)).copy_a) === MB.Guarded()
        @test MB.copy_bounds(MB.reference_plan(depth=16, stagger=0, exact=false).copy_b) === MB.Guarded()
        @test MB.atom_bounds(MB.output_store(first(GUARDED))) === MB.Guarded()
    end
    @testset "guarded tiles compile without per-element branches" begin
        # Before predicated copies and a branch-free edge epilogue (2026-12-07, LLVM 18):
        # the register tile entered structurization with 1123 blocks, 552 conditional
        # branches and 5129 phis, and Lava took 182 s (178 s of them in StructurizeCFG);
        # the Coop tile with 1519 blocks and 760 branches.
        # The register tile's count is its exact twin's plus the edge code's. Lava guards every
        # store after a throw that would leave an invocation short of a barrier, one branch
        # each (`stopdeadinvocations!`). While the tile mapping divided by run-time values
        # with `divrem`, which can throw for all Lava knows, the exact twin alone entered with
        # 529 blocks and 262 branches (2026-12-08); dividing with `griddivrem`, nothing
        # throws, and it enters with 42 and 19, the register tile with 53 and 26 (2026-12-09,
        # grid_division.jl). A bounded store becomes its own selection only after
        # structurization; per-element stores would add 256.
        outer = structurization_input(MB.GemmKernel{OUTER,true,false,Int64}(), kernelargs(va=true), MB.wgsize(OUTER))
        exact = MB.Config{MB.OuterProduct{8,4,8,8},2,2,2,2,8,(1,1),true,8,Int32,1}
        twin = structurization_input(MB.GemmKernel{exact,true,false,Int64}(), kernelargs(va=true), MB.wgsize(exact))
        @test twin.branches <= 40
        @test outer.blocks - twin.blocks <= 100
        @test outer.branches - twin.branches <= 50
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

lavaarr(T) = Mantle.Lava.LavaDeviceArray{T,2}
"""The argument types of a launch with these operand types and copy flags; its dynamic
shape is fourteen scalars and three divisors (`MB.shape_bindings`)."""
kernelargs(; Ta=Float32, Tc=Float32, va=false, vb=false) =
    Tuple{lavaarr(Tc),lavaarr(Ta),lavaarr(Ta),Nothing,typeof(identity),Val{:r},Val{:k},Val{va},Val{vb},Val{false},Val{false},
          Tuple{ntuple(Returns(Int32), 14)..., ntuple(Returns(Mantle.FastDiv32), 3)...},MB.UnitScale,Float32}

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

function gpu(d, checkcase)
    @testset "guarded register tiles at 0, 1 and ragged extents $(typeof(d))" begin
        for cfg in GUARDED
            MB.fitsdevice(cfg, Mantle.caps(d), Float32) || (@test_skip MB.fitsdevice(cfg, Mantle.caps(d), Float32); continue)
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            for shape in ((m - 3, n + 5, 2k + 1), (1, 1, 1), (1, n + 1, k - 1), (m + 1, 1, 3), (2, 3, 0), (0, n, k), (m, 0, k))
                checkcase(d, cfg, shape; input=Float32, α=0.75f0, β=0.25f0, bias=true, offset=true)
            end
            checkcase(d, cfg, (m + 7, n - 1, 3k + 2); input=Float32, ta=true, tb=true, splits=3)
            # Extents that are multiples of a 16-byte vector: the edge blocks copy with wide loads.
            checkcase(d, cfg, (m + 4, n + 12, 2k + 4); input=Float32, β=0.5f0)
            checkcase(d, cfg, (m - 4, 2n + 4, k + 8); input=Float32, ta=true, tb=true)
        end
    end
    @testset "guarded cooperative-matrix tiles $(typeof(d))" begin
        for cfg in COOPERATIVE
            MB.fitsdevice(cfg, Mantle.caps(d), Float16) || (@test_skip MB.fitsdevice(cfg, Mantle.caps(d), Float16); continue)
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            for shape in ((m - 3, n + 5, 2k + 1), (1, 1, 1), (m + 8, n - 8, k + 8), (2, 3, 0), (0, n, k))
                checkcase(d, cfg, shape; input=Float16, output=Float16, α=0.75f0, β=0.25f0, bias=true, offset=true)
            end
            checkcase(d, cfg, (m + 8, n + 16, 3k + 8); input=Float16, output=Float32)
            checkcase(d, cfg, (m - 5, n + 3, 2k - 1); input=Float16, output=Float32, ta=true, tb=true, splits=2)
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
