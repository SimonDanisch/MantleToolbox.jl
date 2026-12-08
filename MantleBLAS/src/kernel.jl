# ── the kernel ───────────────────────────────────────────────────────────────

# UniformA/UniformB: the host proved `UniformBase` copy addressing for that operand;
# AddressIndex: the device's integer type for full-array address arithmetic.
struct GemmKernel{CFG,UniformA,UniformB,AddressIndex} <: Function end

"""
    MultiplyBody(a, b, update, streamed)

One K atom step `kt` of a tile multiply, as generation-time expressions reading shared
memory at buffer offsets `oA`/`oB`: `a` loads logical A fragment `i`, `b` logical B
fragment `j`, and `update` applies the matrix operation of A fragment `i` and B fragment
`j` to the accumulator `c_i_j`. The plain multiply loads every fragment of the other
operand first, then each fragment of the `streamed` operand (`:A` or `:B`) with its
products; the prefetch loop places each load and update where its pipeline schedule says.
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
function interleaved(b::MultiplyBody, rows, columns, kt)
    (held, nheld), (streamed, nstreamed) = b.streamed === :B ? ((:A, rows), (:B, columns)) : ((:B, columns), (:A, rows))
    ops = Any[operand_read(b, held, f, kt) for f in 1:nheld]
    for f in 1:nstreamed
        push!(ops, operand_read(b, streamed, f, kt))
        append!(ops, (matrix_update(b, (streamed === :B ? (g, f) : (f, g))..., kt) for g in 1:nheld))
    end
    Expr(:block, ops...)
end

"The config's own atoms: the step's A fragments, then per B fragment its column of products."
function MultiplyBody(cfg::Type{<:Config})
    AT = params(cfg).AT
    MultiplyBody(load_a_expr(AT, cfg), load_b_expr(AT, cfg), :(c_i_j = mma($AT, a_i, b_j, c_i_j)), :B)
end

"""
    prefetch_loop(cfg, schedule, copies, body, shared_offset)

The register-prefetch main loop through one shared buffer or a ring of them: the pipeline
`schedule` lowered with the A and B copy programs `copies` and the [`MultiplyBody`](@ref)
`body`. `shared_offset(op, buffer)` is the expression of the operand's offset in storage
vectors in physical `buffer`, an integer or a uniform runtime expression.
"""
function prefetch_loop(cfg, schedule, (copiesA, copiesB), body::MultiplyBody, shared_offset)
    I = params(cfg).I
    program(op) = op === :A ? copiesA : copiesB
    emitters = (
        read_global = (op, copy, tile) -> quote
            kf = k0 + $I($(tile * bk(cfg)))
            $(program(op).fetches[copy + 1])
        end,
        write_shared = (op, copy, buffer, tile) -> quote
            off = $(shared_offset(op, buffer))
            $(program(op).stores[copy + 1])
        end,
        load_operand = (op, phase, fragment, slot, buffer) -> quote
            $(op === :A ? :oA : :oB) = $(shared_offset(op, buffer))
            $(operand_read(body, op, fragment + 1, phase + 1))
        end,
        matrix_update = (phase, row, column, slot) -> matrix_update(body, row + 1, column + 1, phase + 1),
        # As in the reference lowering: the next phase's loads reuse the operand slot.
        phase_boundary = (phase, slot) -> phase + 1 < schedule.phases ? :(Shaders.compiler_phase_boundary()) : nothing)
    pipeline_body(schedule, bk(cfg), I, emitters)
end

"Offset of physical shared `buffer` among buffers `stride` apart from `base`: a constant,
or one uniform multiply of a runtime buffer."
ring_offset(base, stride, buffer::Integer, I) = :($I($(base + buffer * stride)))
ring_offset(base, stride, buffer, I) = :($I($base) + $buffer * $I($stride))

"""
    single_buffer_kloop(bounds, I, BK, parts)

The K loop through one shared buffer, by the copies' [`CopyBounds`](@ref). An unguarded
copy runs every block alike. A guarded one makes one uniform choice per workgroup, not
per block: a branch between two stagings inside the loop cost the cooperative-matrix
kernel 40% on aligned shapes (70.7 -> 45 TFLOPS at 2304x4096x576 on a 7900 XTX). An
interior workgroup runs whole K blocks unguarded, a workgroup at the edge of C runs them
[`Shifted`](@ref); then every workgroup runs the [`Residue`](@ref) block, if K has one, as
Tensile runs its tail loop after the unrolled one and CuTe its residue tile once
(sm80_mma_multistage.hpp). Each edge staging's addresses are computed where it runs, not
hoisted with the others.
"""
single_buffer_kloop(::Unguarded, I, BK, parts) = quote
    k0 = kstart
    while k0 < K
        kf = k0; $(parts.fetchA); $(parts.fetchB)
        $(parts.stage(0))
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(parts.multiply(0))
        KI.barrier(KI.LOCAL_MEM_FENCE)
        k0 += $I($BK)
    end
end
function single_buffer_kloop(::Guarded, I, BK, parts)
    shifted = parts.edge(Shifted()); residue = parts.edge(Residue())
    quote
        k0 = kstart
        if interior
            while k0 + $I($BK) <= K
                kf = k0; off = $I(0)
                $(parts.fetchA); $(parts.fetchB); $(parts.stage(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(parts.multiply(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                k0 += $I($BK)
            end
        else
            $(shifted[1].setup); $(shifted[2].setup)
            while k0 + $I($BK) <= K
                $(parts.block(shifted))
                k0 += $I($BK)
            end
        end
        if k0 < K
            $(residue[1].setup); $(residue[2].setup)
            $(parts.block(residue))
        end
    end
end

function gemm_body(cfg, LA, LB, VA, VB, SO, TA, TB, SPLIT; staging_emitter, address_index, bounds=copy_bounds(params(cfg).EXACT), multiply_body=MultiplyBody(cfg), shared_lengths=nothing, scratch_size=scratch_bytes(cfg), kloop_body=nothing, epilogue_body=nothing, allocation_body=nothing)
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
    copiesA = staging_emitter(cfg, :A, LA, modeA, TA, Interior())
    copiesB = staging_emitter(cfg, :B, LB, modeB, TB, Interior())
    blocks(c) = (c.setup, Expr(:block, c.fetches...), Expr(:block, c.stores...))
    setupA, fetchA, storeA = blocks(copiesA)
    setupB, fetchB, storeB = blocks(copiesB)
    multiply(buf) = quote
        oA = $I($(buf * LA_)); oB = $I($(BBASE + buf * LB_))
        $((interleaved(multiply_body, STM, STN, kt) for kt in 1:KA)...)
    end
    stage(buf) = quote
        off = $I($(buf * LA_)); $storeA
        off = $I($(BBASE + buf * LB_)); $storeB
    end
    @assert p.ST == 1 || p.EXACT "a double-buffered config must tile exactly"
    kloop = if kloop_body!==nothing
        kloop_body
    elseif prefetch_staging(cfg)
        # Fetch ahead while the current shared tile is multiplied. One buffer takes the
        # reference cadence the bounded plans use: one global copy before each of the first
        # matrix updates, the shared writes overlapping the last one. Left to the backend
        # scheduler, the copies went wherever the register pressure of the rest of the kernel
        # put them (before every update, or after 8, 10 or 14 of 16 on gfx1151), and the speed
        # followed: a burst ahead of the first update stalls it, late copies stall the writes.
        # A ring of ST buffers copies tile t+ST-1 (`reference_pipeline_schedule`).
        schedule = reference_pipeline_schedule(; phases=KA, buffers=p.ST, rows=STM, columns=STN,
            copies_a=length(copiesA.fetches), copies_b=length(copiesB.fetches))
        prefetch_loop(cfg, schedule, (copiesA, copiesB), multiply_body,
            (op, buffer) -> op === :A ? ring_offset(0, LA_, buffer, I) : ring_offset(BBASE, LB_, buffer, I))
    elseif p.ST == 1
        block(copies) = quote
            kf = k0; off = $I(0)
            $(copies[1].fetches...); $(copies[2].fetches...); $(copies[1].stores...); $(copies[2].stores...)
            KI.barrier(KI.LOCAL_MEM_FENCE)
            $(multiply(0))
            KI.barrier(KI.LOCAL_MEM_FENCE)
        end
        edge(access) = (staging_emitter(cfg, :A, LA, modeA, TA, access), staging_emitter(cfg, :B, LB, modeB, TB, access))
        single_buffer_kloop(bounds, I, BK, (; fetchA, fetchB, stage, multiply, block, edge))
    else
        # Two shared buffers, Tensile's schedule: each step stores the block fetched a
        # step earlier into the buffer the previous barrier freed, fetches the next one,
        # multiplies the current one, synchronises once. Two steps per iteration so both
        # buffers' offsets are constants; the one or two blocks left after the loop run
        # outside it. Exact configs only (K a multiple of BK).
        quote
            nb = K ÷ $I($BK)
            kf = $I(0); $fetchA; $fetchB
            $(stage(0))
            kf = $I($BK)
            if nb > $I(1)
                $fetchA; $fetchB
            end
            KI.barrier(KI.LOCAL_MEM_FENCE)
            b = $I(0)
            while b + $I(2) < nb
                $(stage(1))
                kf = (b + $I(2)) * $I($BK)
                $fetchA; $fetchB
                $(multiply(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(stage(0))
                kf = (b + $I(3)) * $I($BK)
                if b + $I(3) < nb
                    $fetchA; $fetchB
                end
                $(multiply(1))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                b += $I(2)
            end
            if b + $I(1) < nb
                $(stage(1))
                $(multiply(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(multiply(1))
            else
                $(multiply(0))
            end
        end
    end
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
