# ── the kernel ───────────────────────────────────────────────────────────────

# UniformA/UniformB: the host proved `UniformBase` copy addressing for that operand;
# AddressIndex: the device's integer type for full-array address arithmetic.
struct GemmKernel{CFG,UniformA,UniformB,AddressIndex} <: Function end

"""
    MultiplyBody(shared, index, count, reads, updates)

One K atom step `kt` of a tile multiply: `shared` loads the fragments every product of
the step uses, then for `index` in `1:count` a group's `reads` load its own fragment and
its `updates` apply that group's matrix operations to the accumulators `c_i_j`. All are
generation-time expressions in `kt`, reading shared memory at buffer offsets `oA`/`oB`.
The plain multiply interleaves each group's reads with its products; the prefetch loop
issues every read, its compiler boundary and the next block's global loads, then every
product, whichever body supplies them.
"""
struct MultiplyBody
    shared::Expr
    index::Symbol
    count::Int
    reads::Expr
    updates::Expr
end
fragment_reads(b::MultiplyBody) = quote
    $(b.shared)
    Base.Cartesian.@nexprs $(b.count) $(b.index) -> $(b.reads)
end
matrix_products(b::MultiplyBody) = :(Base.Cartesian.@nexprs $(b.count) $(b.index) -> $(b.updates))
interleaved(b::MultiplyBody) = quote
    $(b.shared)
    Base.Cartesian.@nexprs $(b.count) $(b.index) -> begin
        $(b.reads)
        $(b.updates)
    end
end

"The config's own atoms: the step's A fragments, then per B fragment its column of products."
function MultiplyBody(cfg::Type{<:Config})
    p = params(cfg); AT = p.AT
    MultiplyBody(:(Base.Cartesian.@nexprs $(p.STM) i -> $(load_a_expr(AT, cfg))), :j, p.STN,
        load_b_expr(AT, cfg), :(Base.Cartesian.@nexprs $(p.STM) i -> c_i_j = mma($AT, a_i, b_j, c_i_j)))
end

function gemm_body(cfg, LA, LB, VA, VB, SO, TA, TB, SPLIT; staging_emitter, multiply_body=MultiplyBody(cfg), store_body=nothing, shared_lengths=nothing, scratch_size=scratch_bytes(cfg), kloop_body=nothing, epilogue_body=nothing, allocation_body=nothing)
    p = params(cfg); AT = p.AT; I = p.I
    STM, STN, KA = p.STM, p.STN, p.KA
    BM, BN, BK = bm(cfg), bn(cfg), bk(cfg)
    LA_, LB_ = shared_lengths===nothing ? (smem_len(cfg, :A),smem_len(cfg, :B)) : shared_lengths
    # Shared output can span both operands' former storage after the main loop.
    BBASE = SO ? p.ST * LA_ : 0
    st = smemtype(cfg)
    nexp(n, v, ex) = :(Base.Cartesian.@nexprs $n $v -> $ex)
    lanesetup = AT <: RegisterTile ? :((lr, lc) = splitidx(lane, Val($(lane_rows(AT))))) : :()
    # Interior blocks (the workgroup's tile inside C, a whole K block) stage with 16-byte
    # loads where the host found them aligned, else with unguarded element loads; an
    # inexact config adds a guarded staging for the blocks at the edges.
    modeA = VA ? :vec : :plain; modeB = VB ? :vec : :plain
    setupA, fetchA, storeA = staging_emitter(cfg, :A, LA, modeA, TA)
    setupB, fetchB, storeB = staging_emitter(cfg, :B, LB, modeB, TB)
    edgesetupA, edgefetchA, edgestoreA = p.EXACT ? (nothing, nothing, nothing) : staging_emitter(cfg, :A, LA, :guarded, TA)
    edgesetupB, edgefetchB, edgestoreB = p.EXACT ? (nothing, nothing, nothing) : staging_emitter(cfg, :B, LB, :guarded, TB)
    multiply(buf) = quote
        oA = $I($(buf * LA_)); oB = $I($(BBASE + buf * LB_))
        Base.Cartesian.@nexprs $KA kt -> $(interleaved(multiply_body))
    end
    # The prefetch loop multiplies in two phases: a K step's fragments are all read from
    # shared memory, then the next block's global loads issue with its matrix operations.
    # Without the boundary the backend scheduler places those loads by the occupancy it
    # infers from the rest of the kernel, so an unrelated epilogue change can sink them
    # below most of the WMMAs.
    prefetch_multiply(buf, fetch) = quote
        oA = $I($(buf * LA_)); oB = $I($(BBASE + buf * LB_))
        Base.Cartesian.@nexprs $KA kt -> begin
            $(fragment_reads(multiply_body))
            Shaders.compiler_phase_boundary()
            if kt == 1
                $fetch
            end
            $(matrix_products(multiply_body))
        end
    end
    stage(buf) = quote
        off = $I($(buf * LA_)); $storeA
        off = $I($(BBASE + buf * LB_)); $storeB
    end
    @assert p.ST == 1 || p.EXACT "a double-buffered config must tile exactly"
    kloop = if kloop_body!==nothing
        kloop_body
    elseif prefetch_staging(cfg)
        # Fetch the next block while the current shared tile is multiplied.
        # The final multiply does not need another shared-memory overwrite.
        quote
            k0 = kstart
            kf = k0; $fetchA; $fetchB
            while k0 + $I($BK) < K
                $(stage(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(prefetch_multiply(0, :(kf = k0 + $I($BK); $fetchA; $fetchB)))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                k0 += $I($BK)
            end
            $(stage(0))
            KI.barrier(KI.LOCAL_MEM_FENCE)
            $(multiply(0))
        end
    elseif p.ST == 1 && p.EXACT
        quote
            k0 = kstart
            while k0 < K
                kf = k0; $fetchA; $fetchB
                $(stage(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(multiply(0))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                k0 += $I($BK)
            end
        end
    elseif p.ST == 1
        # One uniform choice per workgroup, not per block: a branch between the two
        # stagings inside the loop cost the cooperative-matrix kernel 40% on aligned
        # shapes (70.7 -> 45 TFLOPS at 2304x4096x576 on a 7900 XTX). An interior
        # workgroup runs whole K blocks unguarded and at most one guarded tail block;
        # a workgroup at the edge runs every block guarded. The guarded staging's
        # addresses are computed where it runs, not hoisted with the others.
        edgeblock = quote
            $edgesetupA; $edgesetupB
            kf = k0; off = $I(0)
            $edgefetchA; $edgefetchB; $edgestoreA; $edgestoreB
            KI.barrier(KI.LOCAL_MEM_FENCE)
            $(multiply(0))
            KI.barrier(KI.LOCAL_MEM_FENCE)
        end
        quote
            k0 = kstart
            if interior
                while k0 + $I($BK) <= K
                    kf = k0; off = $I(0)
                    $fetchA; $fetchB; $storeA; $storeB
                    KI.barrier(KI.LOCAL_MEM_FENCE)
                    $(multiply(0))
                    KI.barrier(KI.LOCAL_MEM_FENCE)
                    k0 += $I($BK)
                end
                if k0 < K
                    $edgeblock
                end
            else
                while k0 < K
                    $edgeblock
                    k0 += $I($BK)
                end
            end
        end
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
        $(epilogue_body===nothing ? quote
            Base.Cartesian.@nexprs $STN j -> Base.Cartesian.@nexprs $STM i -> begin
                $(store_body===nothing ? (SO ? shared_store_expr(cfg) : store_expr(AT, cfg)) : store_body)
            end
        end : epilogue_body)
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
    gemm_body(cfg, LA, LB, VA, VB, SO, TA, TB, SPLIT;
              staging_emitter = (c, op, cont, mode, T) -> staging(c, op, cont, mode, T, address[op]))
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
