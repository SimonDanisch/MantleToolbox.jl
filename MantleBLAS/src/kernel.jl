# ── the kernel ───────────────────────────────────────────────────────────────

# UniformA/UniformB: the host proved `UniformBase` copy addressing for that operand;
# AddressIndex: the device's integer type for full-array address arithmetic.
struct GemmKernel{CFG,UniformA,UniformB,AddressIndex} <: Function end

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
    MultiplyBody(load_a_expr(AT, cfg), load_b_expr(AT, cfg), :(c_i_j = mma($AT, a_i, b_j, c_i_j)), :B)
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

config_pipeline(cfg) = (p = params(cfg); PipelinePlan(buffers=p.ST, phases=p.KA, prefetch=prefetch_staging(cfg)))

function gemm_body(cfg, LA, LB, VA, VB, SO, TA, TB, SPLIT; staging_emitter, address_index, bounds=copy_bounds(params(cfg).EXACT), multiply_body=MultiplyBody(cfg), shared_lengths=nothing, scratch_size=scratch_bytes(cfg), epilogue_body=nothing, allocation_body=nothing, pipeline=config_pipeline(cfg), arena=nothing, source_k=identity, traversal=nothing)
    p = params(cfg); AT = p.AT; I = p.I
    STM, STN, KA = p.STM, p.STN, p.KA
    BM, BN, BK = bm(cfg), bn(cfg), bk(cfg)
    LA_, LB_ = shared_lengths===nothing ? (smem_len(cfg, :A),smem_len(cfg, :B)) : shared_lengths
    # Shared output can span both operands' former storage after the main loop.
    BBASE = SO ? p.ST * LA_ : 0
    st = smemtype(cfg)
    nexp(n, v, ex) = :(Base.Cartesian.@nexprs $n $v -> $ex)
    lanesetup = AT <: RegisterTile ? :((lr, lc) = splitidx(lane, Val($(lane_rows(AT))))) : :()
    # Blocks stage with 16-byte loads where the host found them aligned, else with element
    # loads. Interior blocks (the workgroup's tile inside C, a whole K block) are unguarded;
    # a guarded copy adds the [`Shifted`](@ref) blocks of tiles at the edges and the
    # [`Residue`](@ref) block at the end of K.
    modeA = VA ? :vec : :plain; modeB = VB ? :vec : :plain
    copies(access) = (A = staging_emitter(cfg, :A, LA, modeA, TA, access), B = staging_emitter(cfg, :B, LB, modeB, TB, access))
    interior_copies = copies(Interior())
    @assert p.ST == 1 || p.EXACT "a double-buffered config must tile exactly"
    schedule, expand = pipeline_schedule(pipeline; phases=KA, rows=STM, columns=STN,
        copies_a=length(interior_copies.A.fetches), copies_b=length(interior_copies.B.fetches),
        streamed=multiply_body.streamed)
    # Separate allocations (or one when the output reuses them) place buffers a constant
    # stride apart; an arena places each where it says.
    shared_offset(op, buffer) = arena !== nothing ? shared_offset_code(arena, op, buffer, p.ST, I; unit=sharedwidth(cfg)) :
        op === :A ? ring_offset(0, LA_, buffer, I) : ring_offset(BBASE, LB_, buffer, I)
    lowering(access) = (c = access === Interior() ? interior_copies : copies(access);
        (; setup = Expr(:block, c.A.setup, c.B.setup),
           emitters = pipeline_emitters(cfg, schedule, c, multiply_body, shared_offset, source_k)))
    kloop = quote
        $traversal
        $(pipeline_loop(bounds, schedule, BK, I, lowering; expand))
    end
    setupA, setupB = interior_copies.A.setup, interior_copies.B.setup
    # A caller-supplied allocation (one explicit arena) binds sA and sB itself.
    allocation = allocation_body !== nothing ? allocation_body : quote
        sA = KI.localmemory($st, Val(($(p.ST * (LA_ + (SO ? LB_ : 0))),)))
        $(SO ? :(sB = sA) : :(sB = KI.localmemory($st, Val(($(p.ST * LB_),)))))
    end
    quote
        $allocation
        $(scratch_size > 0 ? :(sC = KI.localmemory(Float32, Val(($(scratch_size ÷ 4),)))) : nothing)
        tid = (KI.get_local_id().x - 1) % $I
        # tile order: groups of G column blocks share a row block's A tile in cache
        nbm = (M + $I($(BM - 1))) ÷ $I($BM); nbn = (N + $I($(BN - 1))) ÷ $I($BN)
        # split K: the grid is the tiles times the splits; split `sp` multiplies K range
        # [kstart, kstart + ksplit) into its own plane of C, `ps` elements apart
        $(SPLIT ? quote
            sp, blk = divrem((KI.get_group_id().x - 1) % $I, nbm * nbn)
            kstart = sp * ksplit
            K = min(K, kstart + ksplit)
            co = co + sp * ps
        end : quote
            blk = (KI.get_group_id().x - 1) % $I
            kstart = $I(0)
        end)
        grp, r = divrem(blk, $I($(p.G)) * nbm)
        first = grp * $I($(p.G))
        # Every dispatched group has at least one column tile. State that bound
        # explicitly so division cannot introduce exception branches around the
        # matrix operations that follow it.
        gw = max($I(1), min($I($(p.G)), nbn - first))
        bi, bjr = divrem(r, gw)
        tm = bi * $I($BM); tn = (first + bjr) * $I($BN)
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
        $(epilogue_body===nothing ? epilogue_expr(cfg, SO, address_index) : epilogue_body)
        return nothing
    end
end

# Operand layouts are part of the kernel's type: LA = :r if A's m is contiguous (column
# major), :k if its k is; LB = :k if B's k is contiguous (column major), :r if its n is.
# VA/VB: whether that operand is staged with 16-byte loads.
# SO: reuse shared staging for the output, selected by fragment size, K and alignment.
# Shape and stride arguments arrive as values, or as `Val`s for a kernel compiled for one
# shape: those are bound as constants at the top of the body, so the compiler folds every
# address computation they enter.
function config_gemm_body(cfg, UA, UB, AI, LA, LB, VA, VB, SO, TA, TB, SPLIT)
    address = (A = copy_address(UA, AI), B = copy_address(UB, AI))
    gemm_body(cfg, LA, LB, VA, VB, SO, TA, TB, SPLIT; address_index = AI,
              staging_emitter = (c, op, cont, mode, T, access) -> staging(c, op, cont, mode, T, address[op], access))
end

@generated function (::GemmKernel{CFG,UA,UB,AI})(C, A, B, bias, epi, ::Val{LA}, ::Val{LB}, ::Val{VA}, ::Val{VB}, ::Val{SO}, ::Val{SPLIT},
        M, N, K, co, cr, cc, ao, ar, ac, bo, br, bc, ksplit, ps, α, β) where {CFG,UA,UB,AI,LA,LB,VA,VB,SO,SPLIT}
    I = params(CFG).I
    names = (:M, :N, :K, :co, :cr, :cc, :ao, :ar, :ac, :bo, :br, :bc, :ksplit, :ps)
    types = (M, N, K, co, cr, cc, ao, ar, ac, bo, br, bc, ksplit, ps)
    statics = [:($n = $(I(t.parameters[1]))) for (n, t) in zip(names, types) if t <: Val]
    quote
        $(statics...)
        $(config_gemm_body(CFG, UA, UB, AI, LA, LB, VA, VB, SO, eltype(A), eltype(B), SPLIT))
    end
end
