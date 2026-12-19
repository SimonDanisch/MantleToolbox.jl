module GuardedEdgeTests
using Test, Random, Mantle, Shaders
import KernelInterface as KI
import MantleBLAS as MB
using ..TestSupport

# Guarded (EXACT=false) tiles at the edges of C. Their copies lower per K block: shifted
# blocks of edge tiles read only inside the operand, the residue block past K reads zero
# through `Shaders.bounded_load`; edge tiles store through `Shaders.bounded_store!`.

"""Memory holding an operand from element `first` to its last, `last`: a read must fall in
that span, where a strided operand's gaps between its elements are. Only the elements are
stored, so an operand may span more than 4 GiB; gaps read NaN, so a gap read where an element
belongs shows."""
struct OperandMemory{T} <: AbstractVector{T}
    data::Dict{Int,T}
    first::Int
    last::Int
end
Base.size(x::OperandMemory) = (x.last,)
function Base.getindex(x::OperandMemory{T}, i::Int) where {T}
    x.first <= i <= x.last || throw(ArgumentError("read of memory index $i outside the operand's span $(x.first):$(x.last)"))
    get(x.data, i, T(NaN))
end
"`rows` x `k` elements from one-based `offset` on, `(xr, xk)` apart; the memory ends at the last."
function operand_memory(rng, ::Type{T}, rows, k, offset, (xr, xk)) where {T}
    data = Dict(offset + r * xr + c * xk => T(rand(rng, Float32) + 1f0) for r in 0:rows-1 for c in 0:k-1)
    OperandMemory(data, offset, offset + (rows - 1) * xr + (k - 1) * xk)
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
function Shaders.bounded_load(::Type{S}, p::CheckedPointer{T}, offset::U, limit::U) where {S,T,U<:Unsigned}
    p.byte >= (p.mem.first - 1) * sizeof(T) || error("a bounded region starts before the operand")
    limit <= p.mem.last * sizeof(T) - p.byte || error("a bounded region of $limit bytes passes the operand's end")
    offset < limit || return Shaders.zero_value(S)
    Int128(offset) + sizeof(S) <= limit || error("an access at $offset straddles the limit $limit")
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

"""A plan's copy program of operand `op` for `access` blocks, its bounded offsets of type
`offsets`, evaluated on the CPU for every lane: the fetched elements and the ones expected at
the coordinates its copy map names."""
function plan_block(p, op, mode, access, X, xo, strides, origin, extent, address; offsets=UInt32)
    cfg = MB.plan_tile(p); I = MB.params(cfg).I
    copy = op === :A ? p.copy_a : p.copy_b
    (; setup, fetches) = MB.planned_copy_program(p, op, :r, mode, eltype(X), address, Int64, access, offsets)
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

# Guarded register tiles (64 x 64 x 16, 128 x 128 x 8 and 128 x 128 x 16) and cooperative-matrix
# tiles (a 192-row tile whose copy passes do not cover whole rows of blocks, and a 64 x 128 one).
const OUTER = MB.GemmTile{MB.OuterProduct{8,4,8,8},2,2,2,2,8,64,false,Int32}
const GUARDED = (MB.GemmTile{MB.OuterProduct{4,4,8,8},1,1,2,2,16,64,false,Int32},
                 MB.GemmTile{MB.OuterProduct{4,4,8,8},2,2,2,2,8,64,false,Int32},
                 MB.GemmTile{MB.OuterProduct{4,8,8,4},2,2,2,2,16,32,false,Int32})
const COOPERATIVE = (MB.GemmTile{MB.Coop,6,4,2,2,2,32,false,Int32},
                     MB.GemmTile{MB.Coop,2,4,2,2,4,32,false,Int32})
const FACTS = Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
elementtype(tile) = MB.atomof(tile) <: MB.Cooperative ? Float16 : Float32
"A tile's plans walking either input dimension first (a matrix tile's shared minor dimensions follow)."
layoutplans(tile, facts=FACTS) = (testplan(tile, facts; layouts=(:r, :k)), testplan(tile, facts; layouts=(:k, :r)))

function cpu()
    @testset "bounded loads and stores (the vocabulary's definition)" begin
        xs = Float32[1, 2, 3, 4, 5, 6, 7, 8]
        GC.@preserve xs begin
            p = pointer(xs)
            for (P, q) in ((Ptr{Float32}, p), (Core.LLVMPtr{Float32,0}, reinterpret(Core.LLVMPtr{Float32,0}, p)))
                @test Shaders.bounded_load(Float32, q, UInt32(8), UInt32(16)) === 3f0
                @test Shaders.bounded_load(Float32, q, UInt32(16), UInt32(16)) === 0f0
                @test Shaders.bounded_load(Float32, q, MB.outside(UInt32), UInt32(16)) === 0f0
                @test Shaders.bounded_load(Float32, q, UInt64(4), UInt64(8)) === 2f0
                @test Shaders.bounded_load(Float32, q, MB.outside(UInt64), UInt64(16)) === 0f0
                @test Shaders.bounded_load(MB.U4, q, UInt32(16), UInt32(32)) === MB.U4(VecElement.(reinterpret(UInt32, xs[5:8])))
                @test Shaders.bounded_load(MB.U4, q, UInt32(16), UInt32(16)) === Shaders.zero_value(MB.U4)
            end
        end
        ys = zeros(Float32, 4)
        GC.@preserve ys begin
            p = pointer(ys)
            Shaders.bounded_store!(p, UInt32(4), UInt32(8), 5f0)
            Shaders.bounded_store!(p, UInt32(8), UInt32(8), 7f0)
            Shaders.bounded_store!(p, MB.outside(UInt32), UInt32(16), 9f0)
            Shaders.bounded_store!(p, MB.outside(UInt64), UInt64(16), 9f0)
            Shaders.bounded_store!(p, UInt64(8), UInt64(12), 6f0)
            Shaders.bounded_store!(reinterpret(Core.LLVMPtr{Float32,0}, p), UInt32(0), UInt32(8), 3f0)
        end
        @test ys == Float32[3, 5, 6, 0]
        @test Shaders.zero_value(MB.V4h) === ntuple(_ -> VecElement(Float16(0)), 4)
    end
    @testset "a residue limit cuts at 32 bits only past them" begin
        @test MB.residue_limit(Int64(3), Int64(2), Int64(1), Int64(10), 4, UInt32) === UInt32((2 + 10 + 1) * 4)
        @test MB.residue_limit(Int64(2), Int64(2^30), Int64(1), Int64(4), 4, UInt32) === typemax(UInt32)
        @test MB.residue_limit(Int64(2), Int64(2^30), Int64(1), Int64(4), 4, UInt64) === UInt64((1 + (2^30 - 1) * 4 + 1) * 4)
        @test MB.residue_limit(Int32(3), Int32(2), Int32(1), Int32(10), 2, UInt32) === UInt32((2 + 10 + 1) * 2)
        @test MB.residue_limit(Int32(3), Int32(2), Int32(1), Int32(10), 2, UInt64) === UInt64((2 + 10 + 1) * 2)
    end
    # Tensile's shadow limit (KernelWriterAssembly.py 5250-5270, 8083-8117, 8603-8608): each K
    # block's origin advances by the K increment and its limit is the span left, so origin plus
    # limit stays the operand's end; a 32-bit limit is cut to `typemax(UInt32)` while the span
    # left does not fit and is exact from the first block where it does.
    @testset "a block's origin plus its limit stays the operand's end" begin
        rows, K, xr, xk, bytes, BK = 100, 9000, 1, (1 << 18) + 3, 4, 32
        last = ((rows - 1) * xr + (K - 1) * xk + 1) * bytes
        cut = 0
        for kf in 0:BK:K-1
            origin = kf * xk * bytes
            wide = MB.residue_limit(Int64(rows), Int64(K - kf), Int64(xr), Int64(xk), bytes, UInt64)
            narrow = MB.residue_limit(Int64(rows), Int64(K - kf), Int64(xr), Int64(xk), bytes, UInt32)
            @test origin + wide == last
            if last - origin <= typemax(UInt32)
                @test origin + narrow == last
            else
                @test narrow === typemax(UInt32)
                cut += 1
            end
        end
        @test 0 < cut < cld(K, BK)
    end
    @testset "bounded offsets are 64-bit where a block's elements pass 32 bits" begin
        # A 1 x 2 block of Float32s xk elements apart ends at byte (xk + 1) * 4. A 32-bit limit
        # covers only what ends at or below typemax(UInt32), the most it says, so an element
        # starting at 2^32 - 4 needs 64 bits though its offset is 32-bit.
        @test MB.bounded_offset_type(1, 2, (1, (1 << 30) - 2), 4) === UInt32
        @test MB.bounded_offset_type(1, 2, (1, (1 << 30) - 1), 4) === UInt64
        @test MB.uniform_offsets_fit(1, 2, (1, (1 << 30) - 1), 4)
        @test MB.bounded_offset_type(1, 1, (1 << 40, 1 << 40), 4) === UInt32
        @test MB.bounded_offset_type(0, 0, (1, 1), 2) === UInt32
        @test_throws ArgumentError MB.bounded_offset_type(2, 2, (1, -1), 4)
        cfg = first(GUARDED); BM, BN, BK = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
        @test (BM, BN, BK) == (64, 64, 16)
        dense(m, n) = (nothing, 1, 1, m)
        @test MB.bounded_offsets(cfg, (100, 100, 100), dense(100, 100), dense(100, 100), dense(100, 100), Float32, Float32, Float32) ===
            Tuple{UInt32,UInt32,UInt32}
        # A K-strided A whose R x BK block spans 15 * 2^27 * 4 bytes; only its first BK
        # columns and the problem's rows count, so a short K or a narrow C stay 32-bit.
        M = 1 << 27
        @test MB.bounded_offsets(cfg, (M, 3, 40), dense(M, 40), dense(40, 3), dense(M, 3), Float32, Float32, Float32) ===
            Tuple{UInt64,UInt32,UInt32}
        @test MB.bounded_offsets(cfg, (M, 3, 2), dense(M, 2), dense(2, 3), dense(M, 3), Float32, Float32, Float32) ===
            Tuple{UInt32,UInt32,UInt32}
        # An output tile 64 columns of 2^25 rows wide, B's rows 2^30 elements apart.
        @test MB.bounded_offsets(cfg, (1 << 25, 64, 2), dense(1 << 25, 2), dense(2, 64), dense(1 << 25, 64), Float32, Float32, Float32) ===
            Tuple{UInt32,UInt32,UInt64}
        @test MB.bounded_offsets(cfg, (3, 64, 20), dense(3, 20), (nothing, 1, 1, 1 << 30), dense(3, 64), Float32, Float32, Float32) ===
            Tuple{UInt32,UInt64,UInt32}
        exact = MB.GemmTile{MB.OuterProduct{4,4,8,8},1,1,2,2,16,64,true,Int32}
        @test MB.bounded_offsets(exact, (M, 64, 32), dense(M, 32), (nothing, 1, 1, 1 << 30), dense(M, 64), Float32, Float32, Float32) ===
            Tuple{UInt32,UInt32,UInt32}
        @test MB.output_offset(Int32(BM - 1), Int32(BN - 1), Int32(1), Int32(1 << 25), Float32, UInt64) ===
            UInt64((BM - 1 + (BN - 1) * (1 << 25)) * 4)
        @test MB.output_offset(Int32(3), Int32(2), Int32(1), Int32(10), Float16, UInt32) === UInt32((3 + 20) * 2)
    end
    @testset "edge blocks read inside the operand and zero past K" begin
        rng = MersenneTwister(11)
        address = MB.BlockBase{Int64}()
        for access in (MB.Shifted(), MB.Residue())
            # Element loads of register and cooperative-matrix tiles: their plans walking either
            # input dimension first. The 192-row Coop tile's
            # passes do not cover whole rows of blocks (its partition composes at run time).
            for cfg in (GUARDED..., COOPERATIVE...), op in (:A, :B)
                T = elementtype(cfg)
                plans = layoutplans(cfg)
                blocks(access, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg)) do strides, origin, extent, _
                    X = operand_memory(rng, T, extent..., 5, strides)
                    for p in plans
                        @test matches(plan_block(p, op, :plain, access, X, 5, strides, origin, extent, address)...)
                    end
                end
            end
            # 16-byte loads along the operand's contiguous dimension, its extent along them
            # a multiple of the vector, as the host requires; both copy addresses.
            for cfg in (GUARDED..., COOPERATIVE...), p in layoutplans(cfg), op in (:A, :B),
                address in (MB.BlockBase{Int64}(), MB.UniformBase{Int64}())
                T = elementtype(cfg); V = 16 ÷ sizeof(T)
                copy = op === :A ? p.copy_a : p.copy_b
                vd = MB.copy_access_metadata(copy).direction
                MB.copy_width(copy) == V || continue
                blocks(access, op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg); pad=V, multiple=V) do strides, origin, extent, contiguous
                    contiguous === vd || return
                    X = operand_memory(rng, T, extent..., 1 + V, strides)
                    @test matches(plan_block(p, op, :vec, access, X, 1 + V, strides, origin, extent, address)...)
                end
            end
            # The guarded reference recipes: four halves per copy, or eight packed in pairs.
            for p in (knownplan(depth=16, stagger=0, exact=false), knownplan(depth=32, stagger=0, exact=false)),
                op in (:A, :B), mode in (:plain, :vec)
                cfg = MB.plan_tile(p); width = MB.copy_width(op === :A ? p.copy_a : p.copy_b)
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
    # Blocks spanning more than 4 GiB, rows or K values 2^29 elements apart: copy programs of
    # 64-bit bounded offsets read every element inside the operand, which 32-bit offsets
    # cannot address. Before 64-bit offsets existed the host refused such a launch.
    @testset "edge blocks past 4 GiB read with 64-bit offsets" begin
        rng = MersenneTwister(12)
        far = 1 << 29
        for access in (MB.Shifted(), MB.Residue()), cfg in (GUARDED..., COOPERATIVE...), op in (:A, :B)
            T = elementtype(cfg); V = 16 ÷ sizeof(T)
            R, BK = op === :A ? MB.bm(cfg) : MB.bn(cfg), MB.bk(cfg)
            for (mode, step) in ((:plain, 1), (:vec, V)), contiguous in (:r, :k)
                if mode === :vec
                    plans = filter(p -> (c = op === :A ? p.copy_a : p.copy_b;
                        MB.copy_width(c) == V && MB.copy_access_metadata(c).direction === contiguous), layoutplans(cfg))
                    isempty(plans) && continue
                else
                    plans = layoutplans(cfg)
                end
                # A ragged edge at (R, BK): whole K blocks for a shifted block, a K tail for a residue one.
                r0, kf = R, BK
                RT, K = r0 + R - 3step, kf + (access isa MB.Shifted ? BK : BK - step)
                strides = contiguous === :r ? (1, far) : (far, 1)
                @test MB.bounded_offset_type(min(R, RT - r0), min(BK, K - kf), strides, sizeof(T)) === UInt64
                X = operand_memory(rng, T, RT, K, 1 + step, strides)
                for p in plans
                    @test matches(plan_block(p, op, mode, access, X, 1 + step, strides, (r0, kf), (RT, K), MB.BlockBase{Int64}();
                                             offsets=UInt64)...)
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
        p, q = layoutplans(first(COOPERATIVE))
        for op in (:A, :B), address in (MB.UniformBase{Int64}(), MB.BlockBase{Int64}())
            prog = MB.planned_copy_program(p, op, :r, :vec, Float16, address, Int64, MB.Shifted())
            @test occursin("min(", string(prog.setup)) && !occursin("min(", string(Expr(:block, prog.fetches...)))
            @test !occursin("bounded_load", string(Expr(:block, prog.fetches...)))
        end
        for access in (MB.Interior(), MB.Shifted(), MB.Residue())
            prog = MB.planned_copy_program(q, :A, :k, :plain, Float16, MB.BlockBase{Int64}(), Int64, access)
            fetches = string(Expr(:block, prog.fetches...))
            @test occursin("planelement", fetches) && !occursin("Layout", fetches)
        end
    end
    @testset "an unguarded copy has only interior blocks" begin
        p = testplan(MB.GemmTile{MB.OuterProduct{4,4,8,8},1,1,2,2,16,64,true,Int32}, FACTS)
        @test MB.copy_bounds(p.copy_a) === MB.Unguarded()
        @test_throws MB.UnsupportedPlan MB.planned_copy_program(p, :A, :r, :plain, Float32, MB.BlockBase{Int64}(), Int64, MB.Residue())
        @test MB.copy_bounds(first(layoutplans(first(GUARDED))).copy_a) === MB.Guarded()
        @test MB.copy_bounds(knownplan(depth=16, stagger=0, exact=false).copy_b) === MB.Guarded()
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
        guarded = testplan(OUTER, FACTS)
        outer = structurization_input(MB.GemmKernel{guarded,true,false,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), kernelargs(va=true), MB.wgsize(OUTER))
        # The exact twin copies each tile before multiplying it, as the guarded tile does.
        exact = testplan(MB.GemmTile{MB.OuterProduct{8,4,8,8},2,2,2,2,8,64,true,Int32}, (0,1,8))
        twin = structurization_input(MB.GemmKernel{exact,true,false,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), kernelargs(va=true), MB.wgsize(OUTER))
        @test twin.branches <= 40
        @test outer.blocks - twin.blocks <= 100
        @test outer.branches - twin.branches <= 50
        @test outer.phis <= 1500
        @test outer.seconds < 60
        coop = testplan(MB.GemmTile{MB.Coop,4,4,2,2,2,32,false,Int32}, FACTS)
        matrix = structurization_input(MB.GemmKernel{coop,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), kernelargs(Ta=Float16, va=true, vb=true), 128)
        @test matrix.blocks <= 800
        @test matrix.branches <= 400
        @test matrix.seconds < 60
    end
    @testset "derived tiles are guarded exactly where the problem is ragged" begin
        divides(t, m, n, k) = m % MB.bm(t) == n % MB.bn(t) == k % MB.bk(t) == 0
        for T in (Float32, Float16), (m, n, k) in ((512, 512, 512), (1024, 1024, 1024), (509, 251, 191))
            tiles = map(MB.plan_tile, MB.derive(MB.GemmOperation(m, n, k, T, T, T, (:r, :k), false), FACTS))
            @test all(t -> MB.isexact(t) == divides(t, m, n, k), tiles)
            m == 509 && @test all(t -> !MB.isexact(t), tiles)
        end
    end
end

lavaarr(T) = Mantle.Lava.LavaDeviceArray{T,2}
"""The argument types of a launch with these operand types and copy flags; its dynamic
shape is fourteen scalars and three divisors (`MB.shape_bindings`)."""
kernelargs(; Ta=Float32, Tc=Float32, va=false, vb=false) =
    Tuple{lavaarr(Tc),lavaarr(Ta),lavaarr(Ta),Nothing,Val{1},typeof(identity),Val{:r},Val{:k},Val{va},Val{vb},Val{false},Val{false},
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

"The kernel of a launch, with 64-bit bounded offsets whatever the host chose."
widened(::MB.GemmKernel{P,UA,UB,VC,AI}) where {P,UA,UB,VC,AI} = MB.GemmKernel{P,UA,UB,VC,AI,Tuple{UInt64,UInt64,UInt64}}()

"""A guarded product of `cfg`'s plans with the bounded offsets the host chose and with 64-bit
ones, which only address differently: the same values bit for bit, and the product."""
function check_widened(d, cfg, (M, N, K); T, Tc=Float32, ta=false, tb=false, β=0.5f0, splits=1)
    rng = MersenneTwister(M + N + K)
    ah = T.(rand(rng, Float32, M, K) .- 0.5f0); bh = T.(rand(rng, Float32, K, N) .- 0.5f0)
    ch = Tc.(rand(rng, Float32, M, N) .- 0.5f0)
    A = KI.allocate(d, T, ta ? (K, M) : (M, K)); copyto!(A, ta ? permutedims(ah) : ah)
    B = KI.allocate(d, T, tb ? (N, K) : (K, N)); copyto!(B, tb ? permutedims(bh) : bh)
    a = ta ? transpose(A) : A; b = tb ? transpose(B) : B
    reference = Float32.(ah) * Float32.(bh) .+ β .* Float32.(ch)
    for recipe in layoutplans(cfg, Mantle.caps(d))
        results = map((identity, widened)) do kernel
            C = KI.allocate(d, Tc, (M, N)); copyto!(C, ch)
            if splits == 1
                l = MB.launch(recipe, C, a, b; β, static=false)
                launches = (MB.KernelLaunch(kernel(l.kern), l.args, l.ndrange, l.group),)
            else
                P = Mantle.splitscratch(C, M, N, splits)
                l = MB.launch(recipe, C, a, b; splits, partials=P, static=false)
                launches = (MB.KernelLaunch(kernel(l.kern), l.args, l.ndrange, l.group), MB.reduce_launch(C, P; β))
            end
            MB.launch!(d, launches); KI.synchronize(d)
            Array(C)
        end
        @test results[1] == results[2]
        @test isapprox(Float32.(results[2]), reference; rtol=Tc === Float16 ? 1.5e-3 : 3e-5, atol=2e-5)
    end
end

"""Element `(i, k)`, from zero, of the operands past 4 GiB: multiples of 1/64 below one in
magnitude, so a product's sums over a few of them are exact in Float32."""
pattern(i, k) = Float32(mod(31i + 17k, 97) - 48) / 64f0

"The dense column-major `X` of `rows` rows filled with `pattern`, in a grid-stride loop."
function pattern_kernel!(X, rows::Int64, step::Int64)
    i = Int64(KI.get_global_id().x) - 1
    n = Int64(length(X))
    while i < n
        @inbounds X[i + 1] = pattern(i % rows, i ÷ rows)
        i += step
    end
    return nothing
end
function fill_pattern!(d, X)
    threads = 1 << 20
    MB.launch!(d, (MB.KernelLaunch(pattern_kernel!, (X, Int64(size(X, 1)), Int64(threads)), threads, 256),))
end

"Rows `rows` (from zero) of `C` on the host, one contiguous copy per column."
sampled(C, rows) = reduce(hcat, [Array(view(C, rows .+ 1, j)) for j in 1:size(C, 2)])

"""
The guarded products the host refused before 64-bit bounded offsets, on Float32 register tiles
with K blocks of 16: a K-strided A whose blocks span 4.6 GB (rows 76.8e6, K values that far
apart, so a block's last two K values and a residue's last lie past 4 GiB), copied by element
(M not a multiple of four, 64 x 64) and by 16-byte vector (128 x 128), and an output whose
64-column edge tiles span 6.4 GB (columns 43 to 63 past 4 GiB). They need 6 to 10 GB, so they
run only where the device takes the largest operand in one allocation and has room for all
three, a capability like any other. Sampled rows of the first, a middle and the last row block
are checked against exact sums, after the launch with the host's offsets and after `gemm!`'s
own choice. A device whose address arithmetic is 32-bit (`address_index`, Metal's) refuses
the plan instead.
"""
function past_4gib(d)
    caps = Mantle.caps(d)
    small, outer = GUARDED[1], GUARDED[3]
    # (tile, M, N, K, offsets the host must choose): A's copy by element, by vector (M a
    # multiple of four), and the output.
    cases = ((small, 76_800_002, 3, 31, Tuple{UInt64,UInt32,UInt32}),
             (outer, 76_800_004, 3, 31, Tuple{UInt64,UInt32,UInt32}),
             (small, 3 * (1 << 23) + 8, 64, 3, Tuple{UInt32,UInt32,UInt64}))
    for (cfg, M, N, K, offsets) in cases
        BM = MB.bm(cfg)
        plan = testplan(cfg, caps)
        bytes = 4 .* (M * K, K * N, M * N)
        room = fits(plan, caps) && Mantle.maxalloc(d) >= maximum(bytes) &&
            Mantle.capacity(d) >= sum(bytes) + (1 << 30)
        addressable = maximum(bytes) <= typemax(caps.address_index)
        @testset "a guarded $(M)x$(N)x$K product past 4 GiB $(typeof(d))" begin
            if room
                A = KI.allocate(d, Float32, (M, K)); fill_pattern!(d, A)
                bh = [pattern(k, j) for k in 0:K-1, j in 0:N-1]
                B = KI.allocate(d, Float32, (K, N)); copyto!(B, bh)
                C = KI.allocate(d, Float32, (M, N)); fill_pattern!(d, C)
                try
                    if addressable
                        rows = (0:BM+2, M÷2:M÷2+2, M-BM-3:M-1)
                        want(r, β) = [Float32(sum(Float64(pattern(i, k)) * bh[k+1, j+1] for k in 0:K-1) + β * pattern(i, j))
                                      for i in r, j in 0:N-1]
                        l = MB.launch(plan, C, A, B; β=0.5f0, static=false)
                        @test typeof(l.kern).parameters[end] === offsets
                        # A register tile's A copies run along M: whole 16-byte vectors where M is a multiple of four.
                        @test l.args[9] === Val(M % 4 == 0)
                        MB.launch!(d, (l,)); KI.synchronize(d)
                        foreach(r -> @test(sampled(C, r) == want(r, 0.5f0)), rows)
                        MB.gemm!(C, A, B); KI.synchronize(d)
                        foreach(r -> @test(sampled(C, r) == want(r, 0f0)), rows)
                    else
                        @test_throws MB.UnsupportedPlan MB.launch(plan, C, A, B; β=0.5f0, static=false)
                    end
                finally
                    foreach(KI.unsafe_free!, (A, B, C))
                end
            else
                @test_skip room
            end
        end
    end
end

function gpu(d, checkcase)
    @testset "guarded tiles with 64-bit bounded offsets $(typeof(d))" begin
        caps = Mantle.caps(d)
        cooperative = Mantle.supports(caps, Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
        for cfg in (GUARDED..., (cooperative ? COOPERATIVE : ())...)
            T = elementtype(cfg)
            all(p -> fits(p, caps), layoutplans(cfg, caps)) || (@test_skip all(p -> fits(p, caps), layoutplans(cfg, caps)); continue)
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            check_widened(d, cfg, (m - 3, n + 5, 2k + 1); T)
            # Extents that are multiples of a 16-byte vector: the residue blocks copy with wide loads.
            check_widened(d, cfg, (m + 8, n + 16, 2k + 8); T, ta=true, tb=true)
            check_widened(d, cfg, (m - 5, n + 3, 2k - 1); T, Tc=T, splits=2)
        end
    end
    past_4gib(d)
    @testset "guarded register tiles at 0, 1 and ragged extents $(typeof(d))" begin
        for cfg in GUARDED
            plans = layoutplans(cfg, Mantle.caps(d))
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            for shape in ((m - 3, n + 5, 2k + 1), (1, 1, 1), (1, n + 1, k - 1), (m + 1, 1, 3), (2, 3, 0), (0, n, k), (m, 0, k))
                checkcase(d, plans, shape; input=Float32, α=0.75f0, β=0.25f0, bias=true, offset=true)
            end
            checkcase(d, plans, (m + 7, n - 1, 3k + 2); input=Float32, ta=true, tb=true, splits=3)
            # Extents that are multiples of a 16-byte vector: the edge blocks copy with wide loads.
            checkcase(d, plans, (m + 4, n + 12, 2k + 4); input=Float32, β=0.5f0)
            checkcase(d, plans, (m - 4, 2n + 4, k + 8); input=Float32, ta=true, tb=true)
        end
    end
    @testset "guarded cooperative-matrix tiles $(typeof(d))" begin
        caps = Mantle.caps(d)
        Mantle.supports(caps, Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope())) || return nothing
        for cfg in COOPERATIVE
            plans = layoutplans(cfg, caps)
            m, n, k = MB.bm(cfg), MB.bn(cfg), MB.bk(cfg)
            for shape in ((m - 3, n + 5, 2k + 1), (1, 1, 1), (m + 8, n - 8, k + 8), (2, 3, 0), (0, n, k))
                checkcase(d, plans, shape; input=Float16, output=Float16, α=0.75f0, β=0.25f0, bias=true, offset=true)
            end
            checkcase(d, plans, (m + 8, n + 16, 3k + 8); input=Float16, output=Float32)
            checkcase(d, plans, (m - 5, n + 3, 2k - 1); input=Float16, output=Float32, ta=true, tb=true, splits=2)
        end
    end
    @testset "tune prints one line per compiled candidate $(typeof(d))" begin
        cfg = first(layoutplans(first(GUARDED), Mantle.caps(d)))
        if fits(cfg, Mantle.caps(d))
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
            @test_skip fits(cfg, Mantle.caps(d))
        end
    end
    nothing
end

end
