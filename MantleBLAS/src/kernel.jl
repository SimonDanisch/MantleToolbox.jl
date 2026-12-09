# ── the kernel ───────────────────────────────────────────────────────────────

# UniformA/UniformB: the host proved `UniformBase` copy addressing for that operand;
# AddressIndex: the device's integer type for full-array address arithmetic; BoundedOffsets:
# the host's `bounded_offset_type`s of A's and B's guarded blocks and of C's edge tiles.
struct GemmKernel{CFG,UniformA,UniformB,AddressIndex,BoundedOffsets} <: Function end

"""
    MultiplyBody(a, b, update, streamed)

One K atom step `kt` of a tile multiply, as generation-time expressions reading shared
memory at buffer offsets `oA`/`oB`: `a` loads logical A fragment `i`, `b` logical B
fragment `j`, and `update` applies the matrix operation of A fragment `i` and B fragment
`j` to the accumulator `c_i_j`. Schedules without register prefetch load every fragment
of the other operand first, then each fragment of the `streamed` operand (`:A` or `:B`)
with its products ([`interleaved_phase`](@ref)); the others place each load and update
where their schedule says.
"""
struct MultiplyBody
    a::Expr
    b::Expr
    update::Expr
    streamed::Symbol
end

# The expression `Base.Cartesian.@nexprs` generates for these index values.
instantiate(ex, bindings::Pair{Symbol}...) =
    foldl((e, (s, v)) -> Base.Cartesian.inlineanonymous(Expr(:->, s, e), v), bindings; init = ex)
operand_read(b::MultiplyBody, op, fragment, kt) =
    op === :A ? instantiate(b.a, :i => fragment, :kt => kt) : instantiate(b.b, :j => fragment, :kt => kt)
matrix_update(b::MultiplyBody, i, j, kt) = instantiate(b.update, :i => i, :j => j, :kt => kt)

"The config's own atoms: the step's A fragments, then per B fragment its column of products."
function MultiplyBody(cfg::Type{<:Config})
    AT = params(cfg).AT
    MultiplyBody(load_a_expr(AT, cfg), load_b_expr(AT, cfg), mma_expr(AT), :B)
end

"""
    pipeline_schedule(pipeline; phases, rows, columns, copies_a, copies_b, streamed) -> (schedule, expand)

The schedule of a [`PipelinePlan`](@ref) and whether it lowers with expanded buffers, as
CUTLASS dispatches one `CollectiveMma` on its pipeline policy (collective_mma_decl.hpp,
dispatch_policy.hpp) and Tensile's one KernelWriter varies by PrefetchGlobalRead,
1LDSBuffer and ExpandPointerSwap. One buffer without prefetch: [`whole_tile_schedule`](@ref)
(PrefetchGlobalRead=0). Register prefetch through one buffer or a ring of them:
[`reference_pipeline_schedule`](@ref) (CUTLASS's two-stage and multistage mainloops).
Two buffers without register prefetch: [`register_ahead_schedule`](@ref) with expanded
buffers (PrefetchGlobalRead=2, ExpandPointerSwap).
"""
pipeline_schedule(::PipelinePlan{1,P,S,false}; streamed, shape...) where {P,S} =
    (whole_tile_schedule(; streamed, shape...), false)
pipeline_schedule(::PipelinePlan{2,P,S,false}; streamed, shape...) where {P,S} =
    (register_ahead_schedule(; streamed, shape...), true)
pipeline_schedule(::PipelinePlan{N,P,S,true}; streamed, shape...) where {N,P,S} =
    (reference_pipeline_schedule(; buffers=N, shape...), false)
pipeline_schedule(::PipelinePlan; kwargs...) =
    throw(UnsupportedPlan("three or more shared buffers need register prefetch"))

"""
    pipeline_emitters(cfg, schedule, copies, body, shared_offset, source_k)

The generation-time emitters of every schedule's operations: global copies of tile `t+T`
read source K `source_k(k0 + T*BK)` (the plan's traversal), shared writes and operand
loads address physical buffer `b` at `shared_offset(op, b)` storage vectors, and the
[`MultiplyBody`](@ref) `body` loads fragments and updates accumulators. A phase whose
successor reuses its operand slot ends at a compiler phase boundary.
"""
function pipeline_emitters(cfg, schedule, copies, body::MultiplyBody, shared_offset, source_k)
    @nospecialize
    I = params(cfg).I
    reuses_slots = schedule.operand_slots < schedule.phases
    (; read_global = (op, copy, tile) -> quote
            kf = $(source_k(:(k0 + $I($(tile * bk(cfg))))))
            $(copies[op].fetches[copy + 1])
        end,
       write_shared = (op, copy, buffer, tile) -> quote
            off = $(shared_offset(op, buffer))
            $(copies[op].stores[copy + 1])
        end,
       load_operand = (op, phase, fragment, slot, buffer) -> quote
            $(op === :A ? :oA : :oB) = $(shared_offset(op, buffer))
            $(operand_read(body, op, fragment + 1, phase + 1))
        end,
       matrix_update = (phase, row, column, slot) -> matrix_update(body, row + 1, column + 1, phase + 1),
       phase_boundary = (phase, slot) ->
            reuses_slots && phase + 1 < schedule.phases ? :(Shaders.compiler_phase_boundary()) : nothing)
end

"Offset of physical shared `buffer` among buffers `stride` apart from `base`: a constant,
or one uniform multiply of a runtime buffer."
ring_offset(base, stride, buffer::Integer, I) = :($I($(base + buffer * stride)))
ring_offset(base, stride, buffer, I) = :($I($base) + $buffer * $I($stride))

# The K loop of a schedule over unguarded or guarded copies.
pipeline_loop(::Unguarded, schedule, BK, I, lowering; expand) =
    pipeline_body(schedule, BK, I, lowering(Interior()).emitters; expand)
function pipeline_loop(::Guarded, schedule, BK, I, lowering; expand)
    expand && throw(ArgumentError("guarded copies have no expanded buffers"))
    guarded_pipeline_body(schedule, BK, I, lowering)
end

"""
    gemm_body(plan, UA, UB, VC, AI, BO, LA, LB, VA, VB, SO, TA, TB, SPLIT)

The kernel body of one launch of `plan`, the only kernel generator: its copies lowered by
[`planned_copy_program`](@ref), its K loop from [`pipeline_schedule`](@ref), its multiply
and epilogue from its tiled MMA (a Config's atoms or mapped matrix memory operations).
`UA`/`UB`: the host proved `UniformBase` copy addressing for that operand; `VC`: it proved
[`vector_output`](@ref) for the output the launch writes; `AI`: the address index type;
`BO`: the tuple type of the [`bounded_offset_type`](@ref)s of A's and B's guarded blocks and
C's edge tiles;
`LA`/`LB`: the operands' contiguous dimensions, `VA`/`VB` whether they are copied in 16-byte
vectors; `SO`: the output reuses the shared tiles; `TA`/`TB` the operand element types.
"""
function gemm_body(P, UA, UB, VC, AI, BO, LA, LB, VA, VB, SO, TA, TB, SPLIT)
    # Generation time: compiled once, not once per plan or Config type.
    @nospecialize
    cfg = plan_config(P)
    p = params(cfg); AT = p.AT; I = p.I
    STM, STN, KA = p.STM, p.STN, p.KA
    BM, BN, BK = bm(cfg), bn(cfg), bk(cfg)
    LA_, LB_ = plan_smem_len(P, :A), plan_smem_len(P, :B)
    # Shared output can span both operands' former storage after the main loop.
    BBASE = SO ? p.ST * LA_ : 0
    st = smemtype(cfg)
    nexp(n, v, ex) = :(Base.Cartesian.@nexprs $n $v -> $ex)
    lanesetup = AT <: RegisterTile ? :((lr, lc) = splitidx(lane, Val($(lane_rows(AT))))) : :()
    # Blocks stage with 16-byte loads where the host found them aligned, else with element
    # loads. Interior blocks (the workgroup's tile inside C, a whole K block) are unguarded;
    # a guarded copy adds the [`Shifted`](@ref) blocks of tiles at the edges and the
    # [`Residue`](@ref) block at the end of K.
    address = (A = copy_address(UA, AI), B = copy_address(UB, AI))
    modeA = VA ? :vec : :plain; modeB = VB ? :vec : :plain
    offsets = fieldtypes(BO)
    copies(access) = (A = planned_copy_program(P, :A, LA, modeA, TA, address.A, AI, access, offsets[1]),
                      B = planned_copy_program(P, :B, LB, modeB, TB, address.B, AI, access, offsets[2]))
    interior_copies = copies(Interior())
    multiply_body = mapped_matrix(P) ? mapped_multiply_body(P) : MultiplyBody(cfg)
    @assert p.ST == 1 || p.EXACT "a double-buffered config must tile exactly"
    schedule, expand = pipeline_schedule(P.pipeline; phases=KA, rows=STM, columns=STN,
        copies_a=length(interior_copies.A.fetches), copies_b=length(interior_copies.B.fetches),
        streamed=multiply_body.streamed)
    # Separate allocations (or one when the output reuses them) place buffers a constant
    # stride apart; an arena places each where it says.
    arena = shared_arena(plan_placement(P))
    shared_offset(op, buffer) = arena !== nothing ? shared_offset_code(arena, op, buffer, p.ST, I; unit=sharedwidth(cfg)) :
        op === :A ? ring_offset(0, LA_, buffer, I) : ring_offset(BBASE, LB_, buffer, I)
    source_k(k) = traversal_source_k(P, k)
    lowering(access) = (c = access === Interior() ? interior_copies : copies(access);
        (; setup = Expr(:block, c.A.setup, c.B.setup),
           emitters = pipeline_emitters(cfg, schedule, c, multiply_body, shared_offset, source_k)))
    kloop = quote
        $(traversal_setup(P))
        $(pipeline_loop(copy_bounds(P.copy_a), schedule, BK, I, lowering; expand))
    end
    setupA, setupB = interior_copies.A.setup, interior_copies.B.setup
    # An arena binds sA and sB itself (`shared_allocation`).
    allocation = something(shared_allocation(plan_placement(P), cfg), quote
        sA = KI.localmemory($st, Val(($(p.ST * (LA_ + (SO ? LB_ : 0))),)))
        $(SO ? :(sB = sA) : :(sB = KI.localmemory($st, Val(($(p.ST * LB_),)))))
    end)
    scratch_size = plan_scratch_bytes(P)
    epilogue = mapped_matrix(P) ? mapped_epilogue_body(P, AI, VC) : epilogue_expr(cfg, SO, AI, offsets[3])
    quote
        $allocation
        $(scratch_size > 0 ? :(sC = KI.localmemory(Float32, Val(($(scratch_size ÷ 4),)))) : nothing)
        tid = (KI.get_local_id().x - 1) % $I
        sp, bi, bj = grid_tile((KI.get_group_id().x - 1) % $I, (N + $I($(BN - 1))) ÷ $I($BN), tiles, rows, tail,
                               Val($(p.G)), Val($SPLIT))
        # split K: split `sp` multiplies K range [kstart, kstart + ksplit) into its own plane
        # of C, `ps` elements apart
        $(SPLIT ? quote
            kstart = sp * ksplit
            K = min(K, kstart + ksplit)
            co = co + sp * ps
        end : :(kstart = $I(0)))
        tm = bi * $I($BM); tn = bj * $I($BN)
        s, lane = divrem(tid, $I($(lanes(AT))))
        am = (s % $I($(p.WM))) * $I($(STM * atom_m(AT)))
        an = (s ÷ $I($(p.WM))) * $I($(STN * atom_n(AT)))
        $lanesetup
        bp = bias === nothing ? nothing : pointer(bias)
        $(nexp(STN, :j, nexp(STM, :i, zero_expr(AT, cfg))))
        interior = $(p.EXACT ? true : :((tm + $I($BM) <= M) & (tn + $I($BN) <= N)))
        $setupA
        $setupB
        if kstart < K
            $kloop
        end
        $epilogue
        return nothing
    end
end

# Operand layouts are part of the kernel's type: LA = :r if A's m is contiguous (column
# major), :k if its k is; LB = :k if B's k is contiguous (column major), :r if its n is.
# VA/VB: whether that operand is staged with 16-byte loads.
# SO: reuse shared staging for the output, selected by fragment size, K and alignment.
# A Config launch lowers its launch plan ([`config_launch_plan`](@ref)).
config_gemm_body(cfg, UA, UB, AI, BO, LA, LB, VA, VB, SO, TA, TB, SPLIT) =
    gemm_body(config_launch_plan(cfg, Val(LA), Val(LB), Val(VA), Val(VB), TA, TB), UA, UB, false, AI, BO, LA, LB, VA, VB, SO, TA, TB, SPLIT)

# The body's bindings of the launch shape, the one argument `shape` of type `S`: `M, N, K`,
# C's offset and row and column strides `co, cr, cc`, A's `ao, ar, ac`, B's `bo, br, bc`, the
# split K range `ksplit` and plane stride `ps`, and the tile mapping's divisors `tiles, rows,
# tail` (`grid_divisors`). Each arrives as a value (a divisor as a `Mantle.FastDiv32`), or as
# a `Val` for a kernel compiled for one shape: that binds as a constant of index type `I`, so
# the compiler folds every address computation and division it enters. One argument rather
# than seventeen keeps a generator's arguments, static parameters included, within the 32
# Julia marks `@nospecialize`.
function shape_bindings(::Type{S}, ::Type{I}) where {S<:Tuple,I}
    names = (:M, :N, :K, :co, :cr, :cc, :ao, :ar, :ac, :bo, :br, :bc, :ksplit, :ps, :tiles, :rows, :tail)
    length(names) == fieldcount(S) || throw(ArgumentError("a GEMM launch shape has $(length(names)) entries, not $(fieldcount(S))"))
    [t <: Val ? :($n = $(I(t.parameters[1]))) : :($n = shape[$i]) for (i, (n, t)) in enumerate(zip(names, fieldtypes(S)))]
end

# Quotient and remainder of a grid index `n` by a divisor of the tile mapping. A constant
# (a static shape's) divides plainly and the compiler folds it. A run-time divisor arrives
# as the multiplier and shift the host computed (`Mantle.FastDiv32`, the scheme of CUTLASS's
# FastDivmod): a high multiply, an add and a shift, without the zero and overflow checks of
# an integer division, whose throws Lava turns into branches around every later store.
# Exact for `0 <= n < 2^31` and divisors in `1:typemax(Int32)`, which `grid_divisors` checks.
@inline griddivrem(n::I, d::I) where {I<:Integer} = divrem(n, d)
@inline function griddivrem(n::I, f::Mantle.FastDiv32) where {I<:Integer}
    u = n % UInt32
    q = Mantle.fastdiv(u, f)
    return (q % I, (u - q * f.d) % I)
end

# Workgroup `g`'s split `sp` and output tile `(bi, bj)` in tile units, the split's tiles in
# groups of G column blocks, which share a row block's A tile in cache. The divisors are the
# host's (`grid_divisors`): `tiles` per split, `rows` per group, and the last group's width
# `tail` where G does not divide the `nbn` column blocks. Both divisions of a group's tiles
# are a few instructions, selected rather than branched over.
@inline function grid_tile(g::I, nbn::I, tiles, rows, tail, ::Val{G}, split::Val) where {I<:Integer,G}
    sp, blk = split_tile(g, tiles, split)
    grp, r = griddivrem(blk, rows)
    first = grp * I(G)
    bi, bjr = ifelse(first + I(G) <= nbn, divrem(r, I(G)), griddivrem(r, tail))
    return sp, bi, first + bjr
end
@inline split_tile(g::I, tiles, ::Val{true}) where {I<:Integer} = griddivrem(g, tiles)
@inline split_tile(g::I, tiles, ::Val{false}) where {I<:Integer} = (zero(I), g)

@generated function (::GemmKernel{CFG,UA,UB,AI,BO})(C, A, B, bias, epi, ::Val{LA}, ::Val{LB}, ::Val{VA}, ::Val{VB}, ::Val{SO}, ::Val{SPLIT},
        shape, α, β) where {CFG,UA,UB,AI,BO,LA,LB,VA,VB,SO,SPLIT}
    quote
        $(shape_bindings(shape, params(CFG).I)...)
        $(config_gemm_body(CFG, UA, UB, AI, BO, LA, LB, VA, VB, SO, eltype(A), eltype(B), SPLIT))
    end
end
