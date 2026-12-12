# ── the kernel ───────────────────────────────────────────────────────────────

struct BatchedGemmStrides
    blocks::Mantle.FastDiv32
    output::Int32
    left::Int32
    right::Int32
end

"""
    MultiplyBody(a, b, update, streamed, names)

One K atom step `kt` of a tile multiply, as generation-time expressions reading shared
memory at buffer offsets `oA`/`oB`: `a` loads logical A fragment `i`, `b` logical B
fragment `j`, and `update` applies the matrix operation of A fragment `i` and B fragment
`j` to the accumulator `c_i_j`. `names` are the stems of the A and B fragment variables
(`a` for `a_i`): each operand slot of the schedule holds its own variables, so a phase
loading the next phase's operands (Tensile's PrefetchLocalRead) never overwrites the
fragments the current phase multiplies. Schedules without register prefetch load every
fragment of the other operand first, then each fragment of the `streamed` operand (`:A`
or `:B`) with its products ([`interleaved_phase`](@ref)); the others place each load and
update where their schedule says.
"""
struct MultiplyBody
    a::Expr
    b::Expr
    update::Expr
    streamed::Symbol
    names::NTuple{2,Symbol}
end

"Apply any transform the operand source requires before the GEMM epilogue."
source_epilogue(source, plan, AI) = nothing

# The expression `Base.Cartesian.@nexprs` generates for these index values.
instantiate(ex, bindings::Pair{Symbol}...) =
    foldl((e, (s, v)) -> Base.Cartesian.inlineanonymous(Expr(:->, s, e), v), bindings; init = ex)
# `ex` with every `from` replaced by `to`.
renamed(ex::Symbol, from, to) = ex === from ? to : ex
renamed(ex::Expr, from, to) = Expr(ex.head, Any[renamed(a, from, to) for a in ex.args]...)
renamed(ex, from, to) = ex
"Fragment `index` of the operand variables `stem` in operand slot `slot`."
fragment_name(stem, index) = Symbol(stem, "_", index)
in_slot(ex, stem, index, slot) = renamed(ex, fragment_name(stem, index), Symbol(stem, "_", index, "_slot", slot))
function operand_read(b::MultiplyBody, op, fragment, kt, slot)
    op === :A ? in_slot(instantiate(b.a, :i => fragment, :kt => kt), b.names[1], fragment, slot) :
                in_slot(instantiate(b.b, :j => fragment, :kt => kt), b.names[2], fragment, slot)
end
matrix_update(b::MultiplyBody, i, j, kt, slot) =
    in_slot(in_slot(instantiate(b.update, :i => i, :j => j, :kt => kt), b.names[1], i, slot), b.names[2], j, slot)

"A strided or register-tile plan's own atoms: the step's A fragments, then per B fragment its column of products."
function MultiplyBody(P::GemmPlan)
    AT = atomof(plan_tile(P))
    MultiplyBody(load_a_expr(AT, P), load_b_expr(AT, P), mma_expr(AT), :B, (:a, :b))
end

"""
    pipeline_schedule(pipeline; phases, rows, columns, copies_a, copies_b, streamed) -> (schedule, expand)

The schedule of a [`PipelinePlan`](@ref) and whether it lowers with expanded buffers, as
CUTLASS dispatches one `CollectiveMma` on its pipeline policy (collective_mma_decl.hpp,
dispatch_policy.hpp) and Tensile's one KernelWriter varies by PrefetchGlobalRead,
1LDSBuffer and ExpandPointerSwap. Depth 0: [`whole_tile_schedule`](@ref)
(PrefetchGlobalRead=0). Depth 1 with store stage 1, or depth `d` with store stage 0:
register prefetch through one buffer or a ring of `d+1`, in the pipeline's order
([`pipeliner_schedule`](@ref), the MLIR pipeliner's as IREE drives it, or
[`reference_pipeline_schedule`](@ref), Tensile's). Depth 2 with store stage 1:
[`register_ahead_schedule`](@ref) with expanded buffers (PrefetchGlobalRead=2,
ExpandPointerSwap).
"""
function pipeline_schedule(pipeline::PipelinePlan; streamed, shape...)
    q = pipeline_params(pipeline)
    q.depth == 0 && return (whole_tile_schedule(; streamed, shape...), false)
    (q.depth, q.store_stage) == (2, 1) && return (register_ahead_schedule(; streamed, shape...), true)
    q.store_stage == 0 || q.depth == 1 ||
        throw(UnsupportedPlan("register prefetch deeper than two tiles has no lowering"))
    buffers = shared_buffers(pipeline)
    pipeline_order(pipeline) === :pipeliner &&
        return (pipeliner_schedule(; buffers, operand_slots=q.operand_slots, shape...), false)
    (reference_pipeline_schedule(; buffers, operand_slots=q.operand_slots, shape...), false)
end

"""
    pipeline_emitters(tile, schedule, copies, body, shared_offset, source_k)

The generation-time emitters of every schedule's operations: global copies of tile `t+T`
read source K `source_k(k0 + T*BK)` (the plan's traversal), shared writes and operand
loads address physical buffer `b` at `shared_offset(op, b)` storage vectors, and the
[`MultiplyBody`](@ref) `body` loads fragments and updates accumulators. A phase whose
successor reuses its operand slot ends at a compiler phase boundary.
"""
function pipeline_emitters(tile, schedule, copies, body::MultiplyBody, shared_offset, source_k)
    @nospecialize
    I = params(tile).I
    reuses_slots = schedule.operand_slots < schedule.phases
    (; read_global = (op, copy, ahead) -> quote
            kf = $(source_k(:(k0 + $I($(ahead * bk(tile))))))
            $(copies[op].fetches[copy + 1])
        end,
       write_shared = (op, copy, buffer, ahead) -> quote
            off = $(shared_offset(op, buffer))
            $(copies[op].stores[copy + 1])
        end,
       load_operand = (op, phase, fragment, slot, buffer) -> quote
            $(op === :A ? :oA : :oB) = $(shared_offset(op, buffer))
            $(operand_read(body, op, fragment + 1, phase + 1, slot))
        end,
       matrix_update = (phase, row, column, slot) -> matrix_update(body, row + 1, column + 1, phase + 1, slot),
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
and epilogue from its tiled MMA (its atoms' own loads, or mapped matrix memory operations).
`UA`/`UB`: the host proved `UniformBase` copy addressing for that operand; `VC`: it proved
[`vector_output`](@ref) for the output the launch writes; `AI`: the address index type;
`BO`: the tuple type of the [`bounded_offset_type`](@ref)s of A's and B's guarded blocks and
C's edge tiles;
`LA`/`LB`: the operands' contiguous dimensions, `VA`/`VB` whether they are copied in 16-byte
vectors; `SO`: the output reuses the shared tiles; `TA`/`TB` the operand element types.
"""
function gemm_body(P, UA, UB, VC, AI, BO, LA, LB, VA, VB, SO, TA, TB, SPLIT; batched = false)
    # Generation time: compiled once, not once per plan.
    @nospecialize
    tile = plan_tile(P)
    p = params(tile); AT = p.AT; I = p.I
    STM, STN, KA = p.STM, p.STN, p.KA
    BM, BN, BK = bm(tile), bn(tile), bk(tile)
    buffers = plan_buffers(P)
    LA_, LB_ = plan_smem_len(P, :A), plan_smem_len(P, :B)
    # Shared output can span both operands' former storage after the main loop.
    BBASE = SO ? buffers * LA_ : 0
    st = smemtype(P)
    lanesetup = AT <: OuterProduct ? :((lr, lc) = splitidx(lane, Val($(lane_rows(AT))))) : :()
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
    multiply_body = mapped_matrix(P) ? mapped_multiply_body(P) : MultiplyBody(P)
    buffers == 1 || p.EXACT || throw(UnsupportedPlan("a multi-buffered plan must tile exactly"))
    schedule, expand = pipeline_schedule(P.pipeline; phases=KA, rows=STM, columns=STN,
        copies_a=length(interior_copies.A.fetches), copies_b=length(interior_copies.B.fetches),
        streamed=multiply_body.streamed)
    # Separate allocations (or one when the output reuses them) place buffers a constant
    # stride apart; an arena places each where it says.
    arena = shared_arena(plan_placement(P))
    shared_offset(op, buffer) = arena !== nothing ? shared_offset_code(arena, op, buffer, buffers, I; unit=sharedwidth(P)) :
        op === :A ? ring_offset(0, LA_, buffer, I) : ring_offset(BBASE, LB_, buffer, I)
    source_k(k) = traversal_source_k(P, k)
    lowering(access) = (c = access === Interior() ? interior_copies : copies(access);
        (; setup = Expr(:block, c.A.setup, c.B.setup),
           emitters = pipeline_emitters(tile, schedule, c, multiply_body, shared_offset, source_k)))
    kloop = quote
        $(traversal_setup(P))
        $(pipeline_loop(copy_bounds(P.copy_a), schedule, BK, I, lowering; expand))
    end
    setupA, setupB = interior_copies.A.setup, interior_copies.B.setup
    # An arena binds sA and sB itself (`shared_allocation`).
    allocation = something(shared_allocation(plan_placement(P), tile), quote
        sA = KI.localmemory($st, Val(($(buffers * (LA_ + (SO ? LB_ : 0))),)))
        $(SO ? :(sB = sA) : :(sB = KI.localmemory($st, Val(($(buffers * LB_),)))))
    end)
    scratch_size = plan_scratch_bytes(P)
    epilogue = mapped_matrix(P) ? mapped_epilogue_body(P, AI, VC) : epilogue_expr(P, SO, AI, offsets[3]; vector = VC)
    subgroup_indices = shared_matrix_operands(P) ?
        :((s, lane) = ((KI.get_sub_group_id() - 1) % $I, (KI.get_sub_group_local_id() - 1) % $I)) :
        :((s, lane) = divrem(tid, $I($(p.L))))
    thread_indices = p.WM == p.WN == 1 ? :(s = am = an = $I(0); lane = tid) : quote
        $subgroup_indices
        am = (s % $I($(p.WM))) * $I($(STM * atom_m(AT)))
        an = (s ÷ $I($(p.WM))) * $I($(STN * atom_n(AT)))
    end
    G = traversal_params(P.traversal).group
    quote
        $allocation
        $(scratch_size > 0 ? :(sC = KI.localmemory(Float32, Val(($(scratch_size ÷ 4),)))) : nothing)
        tid = (KI.get_local_id().x - 1) % $I
        group = (KI.get_group_id().x - 1) % $I
        $(batched ? quote
            slab, group = griddivrem(group, batch.blocks)
            co += slab * batch.output
            ao += slab * batch.left
            bo += slab * batch.right
        end : nothing)
        sp, bi, bj = grid_tile(group, (N + $I($(BN - 1))) ÷ $I($BN), tiles, rows, tail,
                               Val($G), Val($SPLIT))
        # split K: split `sp` multiplies K range [kstart, kstart + ksplit) into its own plane
        # of C, `ps` elements apart
        $(SPLIT ? quote
            kstart = sp * ksplit
            K = min(K, kstart + ksplit)
            co = co + sp * ps
        end : :(kstart = $I(0)))
        tm = bi * $I($BM); tn = bj * $I($BN)
        $thread_indices
        $lanesetup
        bp = bias === nothing ? nothing : pointer(bias)
        $(nexp(STN, :j, nexp(STM, :i, zero_expr(AT, tile))))
        interior = $(p.EXACT ? true : :((tm + $I($BM) <= M) & (tn + $I($BN) <= N)))
        $setupA
        $setupB
        if kstart < K
            $kloop
        end
        $(source_epilogue(P.copy_a.source, P, AI))
        $epilogue
        return nothing
    end
end
nexp(n, v, ex) = :(Base.Cartesian.@nexprs $n $v -> $ex)

# The body's bindings of the launch shape, the one argument `shape` of type `S`: `M, N, K`,
# C's offset and row and column strides `co, cr, cc`, A's `ao, ar, ac`, B's `bo, br, bc`, the
# split K range `ksplit` and plane stride `ps`, and the tile mapping's divisors `tiles, rows,
# tail` (`grid_divisors`). Each arrives as a value (a divisor as a `Mantle.FastDiv32`), or as
# a `Val` for a kernel compiled for one shape: that binds as a constant of index type `I`, so
# the compiler folds every address computation and division it enters. One argument rather
# than seventeen keeps a generator's arguments, static parameters included, within the 32
# Julia marks `@nospecialize`. A's source may add entries of its own after them
# ([`source_names`](@ref)).
function shape_bindings(::Type{S}, ::Type{I}, source::Tuple = ()) where {S<:Tuple,I}
    names = (:M, :N, :K, :co, :cr, :cc, :ao, :ar, :ac, :bo, :br, :bc, :ksplit, :ps, :tiles, :rows, :tail, source...)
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
