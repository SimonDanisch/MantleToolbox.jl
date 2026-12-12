# The attention kernel: one workgroup owns a block of queries and a block of the output's
# head (the tiles of `attention_derive.jl`) and walks the keys in blocks. Per key block,
# in FlashAttention-2's order as IREE decomposes `online_attention`
# (Dialect/LinalgExt/IR/AggregatedOpInterfaceImpl.cpp 482-581) and CUTLASS's
# memory-efficient kernel runs it (examples/41_fused_multi_head_attention/kernel_forward.h
# 721-1091):
#   copies     the key block of K and V into shared memory, by the GEMM plans' copies
#   S = Q Kᵀ   the first plan's multiply, Q staged once before the loop
#   scores     S through shared memory, the second plan's P out of it: the online softmax
#              in base 2 (scale and mask times log2 e, AggregatedOpInterfaceImpl.cpp
#              281-289 and 250-255), a row maximum `m` that starts finite (the
#              `useOnlyFiniteValue` identity, 426-428), the rescale exp2(m - m') of the
#              row sum and of O
#   O += P V   the second plan's multiply into accumulators the whole loop keeps
# then O / l through the output's store.

# ── renaming generated code ──────────────────────────────────────────────────

"Every symbol of `ex` that `map` names, replaced."
substituted(ex::Symbol, map) = get(map, ex, ex)
substituted(ex::Expr, map) = Expr(ex.head, Any[substituted(a, map) for a in ex.args]...)
substituted(ex, map) = ex

"The names an expression assigns."
assigned!(names, ex) = names
function assigned!(names, ex::Expr)
    ex.head === :(=) && assigned_target!(names, ex.args[1])
    foreach(a -> assigned!(names, a), ex.args)
    names
end
assigned_target!(names, s::Symbol) = push!(names, s)
assigned_target!(names, ex::Expr) = ex.head === :tuple ? foreach(a -> assigned_target!(names, a), ex.args) : nothing
assigned_target!(names, ex) = nothing

"""The copy program of the second product's B, V, in names of its own: the first product's
copy of K is a B operand too, and both are live in the key loop. Its operand, offset,
strides, block origin, extents and K position are V's (`v`, `vbo`, `vbc`, `vbr`, `n0`,
`Ev`, `Lk`, `kfv`), its shared tile `sV`."""
function value_program(program)
    names = Set{Symbol}()
    foreach(ex -> assigned!(names, ex), (program.setup, program.fetches..., program.stores...))
    map = Dict{Symbol,Symbol}(n => Symbol(:value_, n) for n in names)
    for (from, to) in (:B => :v, :bo => :vbo, :bc => :vbc, :br => :vbr, :tn => :n0, :N => :Ev, :K => :Lk,
                       :kf => :kfv, :sB => :sV, :off => :offv)
        from in names && throw(ArgumentError("a copy program assigns $from, which names its operand"))
        map[from] = to
    end
    (setup = substituted(program.setup, map), fetches = map_tuple(ex -> substituted(ex, map), program.fetches),
     stores = map_tuple(ex -> substituted(ex, map), program.stores))
end
map_tuple(f, t::Tuple) = map(f, t)

"A copy program as one block: its setup, its fetches, then its shared stores at `off`."
copy_block(program, off, I) = quote
    $(program.setup)
    $(Expr(:block, program.fetches...))
    $off = $I(0)
    $(Expr(:block, program.stores...))
end

# ── the products ─────────────────────────────────────────────────────────────

"Expression `ex` of fragment `(i, j)` for every fragment of an `STM x STN` subgroup tile."
fragments(ex, STM, STN) = Expr(:block, [instantiate(ex, :i => i, :j => j) for j in 1:STN for i in 1:STM]...)

"""The multiply of one K tile of `plan` with the [`MultiplyBody`](@ref) `body`: the K
steps of the schedule without register prefetch ([`whole_tile_schedule`](@ref)), each
phase's held fragments, then each streamed fragment with its products
([`interleaved_multiply`](@ref)), lowered by the pipeline's emitters."""
function attention_product(plan, body::MultiplyBody; hold_a = false, finish_column = nothing)
    @nospecialize
    tile = plan_tile(plan); p = params(tile); I = p.I
    shape = (; phases = p.KA, rows = p.STM, columns = p.STN, copies_a = 1, copies_b = 1)
    schedule = whole_tile_schedule(; shape..., streamed = body.streamed)
    emitters = pipeline_emitters(tile, schedule, (A = nothing, B = nothing), body, (op, buffer) -> :($I(0)), identity)
    ops = interleaved_multiply(ReferenceOperations(p.KA, p.STM, p.STN, 1, 1), body.streamed)
    emit(ops) = emit_pipeline_operations(ops, emitters, b -> 0)
    hold_a || return (; setup = nothing, multiply = emit(ops))
    # FlashAttention-2's Is_Q_in_regs trait copies every query fragment before
    # walking the key blocks. Keep the same phase slots and fragment layout.
    loads_a(op) = op isa LoadOperand{:A}
    setup = emit(filter(loads_a, ops))
    if finish_column !== nothing
        # With A already in registers, the scores of a completed column can
        # leave the registers before the next column's B fragments are read.
        uses_column(op, j) =
            (op isa LoadOperand{:B} || op isa MatrixUpdate) && operation_parameters(op)[3] == j
        multiply = Expr(:block, [finish_column(j+1, emit(filter(op -> uses_column(op, j), ops)))
                                  for j in 0:p.STN-1]...)
        return (; setup, multiply)
    end
    return (; setup, multiply = emit(filter(!loads_a, ops)))
end

"The first product's body: Q's fragments from `sA`, K's from `sB`, into the scores `sc_i_j`."
function score_body(plan, direct_query = false)
    AT = atomof(plan_tile(plan))
    a = direct_query ? load_query_expr(AT) : load_a_expr(AT, plan)
    MultiplyBody(a, load_b_expr(AT, plan), renamed(mma_expr(AT), :c_i_j, :sc_i_j), :B, (:a, :b))
end

"""A complete, aligned query fragment can be held directly in the atom's strided
matrix layout. The prologue loads it once, so it needs no shared-memory copy."""
load_query_expr(::Type{Cooperative{M,N,K}}) where {M,N,K} =
    :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(pointer(q),
        ao + AI(q0 + am + Int32((i - 1) * $M)) * AI(qsl) + AI((kt - 1) * $K), qsl, Val(true)))
"The second product's body: P's fragments from `sP`, V's from `sV`, into the output `o_i_j`."
function output_body(plan)
    AT = atomof(plan_tile(plan))
    a = renamed(renamed(load_a_expr(AT, plan), :sA, :sP), :a_i, :p_i)
    b = renamed(renamed(load_b_expr(AT, plan), :sB, :sV), :b_j, :v_j)
    update = renamed(renamed(renamed(mma_expr(AT), :c_i_j, :o_i_j), :a_i, :p_i), :b_j, :v_j)
    MultiplyBody(a, b, update, :B, (:p, :v))
end

# ── per-atom accumulator code ────────────────────────────────────────────────

"""The scores' fragment `(i, j)` into the promoted tile `sS`, row-major with row stride
`ld`: an opaque fragment by one matrix store, a register tile element by element."""
stage_scores_expr(::Type{Cooperative{M,N,K}}, I, ld) where {M,N,K} =
    :(copyto!(sS, $I(1) + (am + $I((i - 1) * $M)) * $I($ld) + an + $I((j - 1) * $N), $I($ld), sc_i_j, Val(true)))
stage_scores_expr(::Type{AT}, I, ld) where {TM,TN,AT<:OuterProduct{TM,TN}} =
    Expr(:block, [:(@inbounds sS[$I(1) + (am + $I((i - 1) * $(atom_m(AT))) + lr * $I($TM) + $I($(t - 1))) * $I($ld) +
                                 an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I($(u - 1))] = sc_i_j[$((u - 1) * TM + t)])
                  for u in 1:TN for t in 1:TM]...)

"""Every output fragment's rows times their factors in `sR`: an opaque fragment times the
factors loaded with column stride 0 (every column the same rows), component by component;
a register tile's elements times their rows' factors."""
function rescale_expr(::Type{Cooperative{M,N,K}}, I, STM, STN) where {M,N,K}
    ex = Any[]
    for i in 1:STM
        f = Symbol(:rowscale_, i)
        push!(ex, :($f = AcceleratedMatrix{Float32,$M,$N,Accumulator}(sR, $I(1) + am + $I($((i - 1) * M)), $I(0))))
        for j in 1:STN
            o = Symbol(:o_, i, :_, j)
            push!(ex, :($o = Mantle.coopmat_mul($o, $f)))
        end
    end
    Expr(:block, ex...)
end
function rescale_expr(::Type{AT}, I, STM, STN) where {TM,TN,AT<:OuterProduct{TM,TN}}
    ex = Any[]
    for i in 1:STM
        f(t) = Symbol(:rowscale_, i, :_, t)
        for t in 1:TM
            push!(ex, :($(f(t)) = @inbounds sR[$I(1) + am + $I($((i - 1) * atom_m(AT))) + lr * $I($TM) + $I($(t - 1))]))
        end
        for j in 1:STN
            o = Symbol(:o_, i, :_, j)
            push!(ex, :($o = $(Expr(:tuple, [:($o[$((u - 1) * TM + t)] * $(f(t))) for u in 1:TN for t in 1:TM]...))))
        end
    end
    Expr(:block, ex...)
end

"""Promote live output fragments after the score tile has been consumed."""
function stage_attention_output(plan)
    tile = plan_tile(plan)
    p = params(tile); I = p.I
    M, N = atom_m(p.AT), atom_n(p.AT)
    BM = bm(tile)
    offset = :($I(1) + am + $I((i - 1) * $M) + (an + $I((j - 1) * $N)) * $I($BM))
    stage = fragments(:(copyto!(sS, $offset, $I($BM), o_i_j)), p.STM, p.STN)
    reload = fragments(:(o_i_j = AcceleratedMatrix{Float32,$M,$N,Accumulator}(sS, $offset, $I($BM))), p.STM, p.STN)
    return (; stage, reload)
end

"""Rescale an opaque accumulator on targets without fragment arithmetic."""
function staged_attention_rescale(plan, storage)
    tile = plan_tile(plan)
    I = params(tile).I; BM, BN = bm(tile), bn(tile)
    threads = wgsize(tile)
    BM * BN % threads == 0 || throw(UnsupportedPlan("an attention tile must spread over its workgroup"))
    quote
        $(storage.stage)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        Base.Cartesian.@nexprs $(BM * BN ÷ threads) part -> begin
            index = tid + $I(part - 1) * $I($threads)
            @inbounds sS[index + $I(1)] *= sR[index % $I($BM) + $I(1)]
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(storage.reload)
    end
end

"""Write a promoted output tile, applying each row's normalization as it leaves
shared memory. Aligned pairs along the head dimension use one word store."""
function staged_attention_output(plan, storage, VO, TO, split)
    tile = plan_tile(plan)
    I = params(tile).I; BM, BN = bm(tile), bn(tile)
    packed = VO === :pack_k
    width = packed ? 2 : 1
    step = wgsize(tile) * width
    BM * BN % step == 0 || throw(UnsupportedPlan("an attention output must spread over its workgroup"))
    factor = split ? 1f0 : :(@inbounds sR[r + $I(1)])
    store = packed ? quote
        y = Float16((@inbounds sS[si + $I($BM)]) * factor)
        unsafe_store!(Mantle.retype_pointer(UInt32, pointer(out, oi)), packhalves(x, y).value)
    end : :(@inbounds out[oi] = x)
    quote
        $(storage.stage)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        Base.Cartesian.@nexprs $(BM * BN ÷ step) part -> begin
            index = tid * $I($width) + $I(part - 1) * $I($step)
            r, c = divrem(index, $I($BN))
            if q0 + r < Lq && n0 + c < Ev
                si = r + c * $I($BM) + $I(1)
                oi = obase + AI(q0 + r) * AI(osl) + AI(n0 + c) * AI(ose)
                factor = $factor
                x = $TO((@inbounds sS[si]) * factor)
                $store
            end
        end
    end
end

"""The output's element `(r, c)`, query `q0 + r` and head column `n0 + c`, stored where both
lie inside the output."""
guarded_output(r, c, value, TO) = quote
    if ($r < Lq) & ($c < Ev)
        @inbounds out[obase + AI($r) * AI(osl) + AI($c) * AI(ose)] = $TO($value)
    end
end

"""
    output_expr(AT, plan, VO, TO)

The output's stores. An opaque fragment of a tile inside the output stores as one matrix
where the host proved the output's head (`VO = :k`) or queries (`:r`) contiguous and
16-byte aligned, row- or column-major; any other goes through the subgroup's region of
the promoted scores tile, its lanes storing elements inside the output (CUTLASS's
epilogue staging, as [`edge_store_expr`](@ref) does for a GEMM). A register tile stores
its elements where they lie inside the output.
"""
function output_expr(::Type{Cooperative{M,N,K}}, plan, VO, TO) where {M,N,K}
    tile = plan_tile(plan); p = params(tile); I = p.I; L = p.L
    M * N % L == 0 || throw(UnsupportedPlan("an output fragment's elements must spread over the subgroup's lanes"))
    staged = quote
        copyto!(sS, Int(s * $I($(M * N))) + 1, $M, o_i_j)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(Expr(:block, [quote
            er, ec = splitidx(lane + $I($(L * (e - 1))), Val($M))
            $(guarded_output(:(q0 + am + $I((i - 1) * $M) + er % $I), :(n0 + an + $I((j - 1) * $N) + ec % $I),
                             :(@inbounds sS[s * $I($(M * N)) + lane + $I($(L * (e - 1) + 1))]), TO))
        end for e in 1:(M * N ÷ L)]...))
        KI.barrier(KI.LOCAL_MEM_FENCE)
    end
    edge = fragments(staged, p.STM, p.STN)
    VO === :none && return edge
    rowmajor = VO === :k
    direct = fragments(:(copyto!(pointer(out),
        Int(obase + AI(q0 + am + $I((i - 1) * $M)) * AI(osl) + AI(n0 + an + $I((j - 1) * $N)) * AI(ose)),
        Int($(rowmajor ? :osl : :ose)), convert(AcceleratedMatrix{$TO,$M,$N,Accumulator}, o_i_j), Val($rowmajor))),
        p.STM, p.STN)
    quote
        if (q0 + $I($(bm(tile))) <= Lq) & (n0 + $I($(bn(tile))) <= Ev)
            $direct
        else
            $edge
        end
    end
end
function output_expr(::Type{AT}, plan, VO, TO) where {TM,TN,AT<:OuterProduct{TM,TN}}
    tile = plan_tile(plan); p = params(tile); I = p.I
    element = Expr(:block, [guarded_output(:(q0 + am + $I((i - 1) * $(atom_m(AT))) + lr * $I($TM) + $I($(t - 1))),
                                           :(n0 + an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I($(u - 1))),
                                           :(o_i_j[$((u - 1) * TM + t)]), TO) for u in 1:TN for t in 1:TM]...)
    fragments(element, p.STM, p.STN)
end

# ── the online softmax ───────────────────────────────────────────────────────

"""`w` consecutive values `p_first .. p_(first+w-1)` as the shared store of `w` elements of
`T`: whole 16-byte vectors, 8-byte vectors, words or one element."""
function packed_run(::Type{Float16}, first, w)
    h(c) = :(Float16($(Symbol(:p_, first + c))))
    w == 8 && return Expr(:tuple, [:(packhalves($(h(c)), $(h(c + 1)))) for c in 0:2:6]...)
    w == 4 && return Expr(:tuple, [:(VecElement($(h(c)))) for c in 0:3]...)
    w == 2 && return :(packhalves($(h(0)), $(h(1))).value)
    h(0)
end
packed_run(::Type{Float32}, first, w) =
    w == 1 ? Symbol(:p_, first) : Expr(:tuple, [:(VecElement($(Symbol(:p_, first + c)))) for c in 0:w-1]...)

# Exports with explicit FP16 roundings need the original score scale.
struct RoundedScoreScale
    value::Float32
end

@inline function rounded_score(dot, scale::RoundedScoreScale, mask)
    scaled = Float16(Float16(dot) * scale.value)
    return Float32(Float16(scaled + mask)) * 1.442695f0
end

"""
    softmax_expr(plan, ragged, masked, exact_queries)

One key block of the online softmax over the promoted scores, by the plan's thread layout
([`softmax_layout`](@ref)): each lane's columns of its rows in base 2, `x = s scale log2e
(+ mask log2e)`, the row maximum over the lane's columns and the row's lanes, the new
maximum `m'`, the factor `exp2(m - m')` into `sR`, `p = exp2(x - m')` into the second
product's A tile, and the row sum `l' = l exp2(m - m') + Σ p`. `ragged`: the block's
keys past `Lk` score -Inf, as IREE pads keys under a -Inf mask (GPUApplyPaddingLevel,
Common/GPU/test/gpu_apply_padding_online_attention.mlir).
"""
function softmax_expr(P, ragged::Bool, masked::Bool, exact_queries::Bool;
                      track_rescale = false, rounded_scores = false)
    @nospecialize
    qt = plan_tile(P.qk); I = params(qt).I; Ts = stagingtype(qt)
    BM = bm(qt); groups = wgsize(qt) ÷ first(softmax_params(P))
    lanes, cpl, rpt = softmax_params(P)
    _, lds = shared_major(score_layout(P))
    pminor, ldp = shared_major(shared_layout(P.pv, :A))
    w = pminor === :k ? gcd(cpl, sharedwidth(P.pv)) : 1
    ex = Any[]
    for q in 1:rpt
        rq = Symbol(:rq_, q); m = Symbol(:mrow_, q); l = Symbol(:lrow_, q)
        partial = q * groups > BM
        push!(ex, :($rq = rg + $I($((q - 1) * groups))))
        row = partial ? :(min($rq, $I($(BM - 1)))) : rq
        for c in 1:cpl
            x = Symbol(:x_, c)
            score = :(@inbounds sS[$I(1) + $row * $I($lds) + c0 + $I($(c - 1))])
            push!(ex, :($x = $(rounded_scores ? score : :($score * scale))))
            key = :(kb0 + c0 + $I($(c - 1)))
            if masked
                inside = exact_queries ? true : :(q0 + $rq < Lq)
                ragged && (inside = :($inside & ($key < Lk)))
                masked_score = rounded_scores ?
                    :(rounded_score($x, scale, @inbounds mask[mi])) :
                    :(muladd(Float32(@inbounds mask[mi]), 1.442695f0, $x))
                push!(ex, quote
                    mi = ifelse($inside, mbase + AI(q0 + $rq) * AI(msq) + AI($key) * AI(msk), mbase)
                    $x = ifelse($inside, $masked_score, $x)
                end)
            end
            ragged && push!(ex, :($x = ifelse($key < Lk, $x, -Inf32)))
        end
        push!(ex, :(mloc = $(foldl((a, b) -> :(Base.FastMath.max_fast($a, $b)), [Symbol(:x_, c) for c in 1:cpl]))))
        for d in 0:trailing_zeros(lanes)-1
            push!(ex, :(mloc = Base.FastMath.max_fast(mloc, KI.shfl_xor(mloc, $(1 << d)))))
        end
        push!(ex, quote
            mnew = Base.FastMath.max_fast($m, mloc)
            alpha = exp2($m - mnew)
        end)
        track_rescale && push!(ex, :(scale_changed |= alpha != 1f0))
        for c in 1:cpl
            push!(ex, :($(Symbol(:p_, c)) = exp2($(Symbol(:x_, c)) - mnew)))
        end
        push!(ex, :(lsum = $(foldl((a, b) -> :($a + $b), [Symbol(:p_, c) for c in 1:cpl]))))
        for d in 0:trailing_zeros(lanes)-1
            push!(ex, :(lsum += KI.shfl_xor(lsum, $(1 << d))))
        end
        push!(ex, :($l = muladd($l, alpha, lsum)), :($m = mnew))
        stores = Any[]
        for c in 0:w:cpl-1
            offset = pminor === :k ? :($rq * $I($ldp) + c0 + $I($c)) : :($rq + (c0 + $I($c)) * $I($ldp))
            push!(stores, :(plan_store_part!(pointer(sP), $offset, $(packed_run(Ts, c + 1, w)), $Ts)))
        end
        push!(stores, :(part == $I(0) && (@inbounds sR[$I(1) + $rq] = alpha)))
        push!(ex, partial ? :(if $rq < $I($BM); $(Expr(:block, stores...)); end) : Expr(:block, stores...))
    end
    Expr(:block, ex...)
end

"""The end of the key loop: each row's factor `1/l` into `sR`, zero for a row whose every
score was -Inf (torch's `_safe_softmax`, as `scaled_dot_product_attention` exports)."""
function normalizer_expr(P)
    qt = plan_tile(P.qk); I = params(qt).I; BM = bm(qt)
    groups = wgsize(qt) ÷ first(softmax_params(P))
    Expr(:block, [quote
        rq = rg + $I($((q - 1) * groups))
        if (part == $I(0)) & (rq < $I($BM))
            @inbounds sR[$I(1) + rq] = ifelse($(Symbol(:lrow_, q)) > 0f0, 1f0 / $(Symbol(:lrow_, q)), 0f0)
        end
    end for q in 1:last(softmax_params(P))]...)
end

"""Write each split's row maximum and exponential sum after its output plane."""
function attention_statistics_expr(P)
    qt = plan_tile(P.qk); BM = bm(qt)
    groups = wgsize(qt) ÷ first(softmax_params(P))
    Expr(:block, [quote
        row = rg + Int32($((q - 1) * groups))
        if part == 0 && row < Int32($BM) && row + q0 < Lq
            i = stats_base + 2 * row
            @inbounds out[i + 1] = $(Symbol(:mrow_, q))
            @inbounds out[i + 2] = $(Symbol(:lrow_, q))
        end
    end for q in 1:last(softmax_params(P))]...)
end

# ── the kernel ───────────────────────────────────────────────────────────────

const ATTENTION_SHAPE = (:Lq, :Lk, :E, :Ev, :qo, :qse, :qsl, :qsh, :qsb, :ko, :kse, :ksl, :ksh, :ksb,
                         :vo, :vse, :vsl, :vsh, :vsb, :oo, :ose, :osl, :osh, :osb, :mo, :msk, :msq, :msh, :msb,
                         :nn, :nq, :nh)

"""
    attention_body(P, UQ, UK, UV, AI, BO, VO, VQ, VK, VV, TQ, TK, TV, TO, MASKED, SPLIT)

The kernel body of one attention plan. `UQ`/`UK`/`UV`: the host proved `UniformBase` copy
addressing for q, k and v; `VQ`/`VK`/`VV`: their 16-byte copies; `AI` the address index
type; `BO` the [`bounded_offset_type`](@ref)s of their guarded blocks; `VO` the output's
proved contiguous dimension (`:k` head, `:r` queries) for matrix stores, else `:none`;
`TQ`... the element types; `MASKED` whether a mask is added to the scores;
`SPLIT` whether the loop writes a partial output and its softmax statistics.
"""
function attention_body(P, UQ, UK, UV, AI, BO, VO, VQ, VK, VV, TQ, TK, TV, TO, MASKED, SPLIT;
                        rounded_scores = false, hold_query = false, direct_query = false)
    @nospecialize
    qk, pv = P.qk, P.pv
    qt, pt = plan_tile(qk), plan_tile(pv)
    p = params(qt); pp = params(pt); AT = p.AT; I = p.I; L = p.L
    BM, BNk, BNv = bm(qt), bn(qt), bn(pt)
    st = smemtype(P.qk)
    staged = shared_matrix_operands(qk)
    score_elements = storage_extent(score_layout(P))
    if staged
        score_elements = max(score_elements, BM * BNv)
        output_storage = stage_attention_output(pv)
        # FlashAttention's lazy rescale with a zero threshold. Dropping a
        # factor of one leaves the online recurrence and its rounding intact.
        rescale = :(if rescale_needed
            $(staged_attention_rescale(pv, output_storage))
        end)
        output = staged_attention_output(pv, output_storage, VO, TO, SPLIT)
    else
        rescale = rescale_expr(AT, I, pp.STM, pp.STN)
        output = output_expr(AT, pv, VO, TO)
    end
    qe, ke, ee, ve = attention_exact(P)
    lanes, cpl, rpt = softmax_params(P)
    _, lds = shared_major(score_layout(P))
    mode(v) = v ? :vec : :plain
    bq, bk_, bv = fieldtypes(BO)
    program(plan, op, V, U, T, access, B) =
        planned_copy_program(plan, op, :k, mode(V), T, copy_address(U, AI), AI, access, B)
    query = program(qk, :A, VQ, UQ, TQ, qe && ee ? Interior() : Residue(), bq)
    key_copy(access) = program(qk, :B, VK, UK, TK, access, bk_)
    value_copy(access) = value_program(program(pv, :B, VV, UV, TV, access, bv))
    kmain = key_copy(ee ? Interior() : Residue()); vmain = value_copy(ve ? Interior() : Shifted())
    lanesetup = AT <: OuterProduct ?
        :((lr, lc) = splitidx(lane, Val($(lane_rows(AT)))); lr = lr % $I; lc = lc % $I) : nothing
    scores = renamed(zero_expr(AT, qt), :c_i_j, :sc_i_j)
    score_store = stage_scores_expr(AT, I, lds)
    score_columns = hold_query && p.STN > 1
    finish_column = score_columns ? (j, multiply) -> quote
        $(Expr(:block, [instantiate(scores, :i => i, :j => j) for i in 1:p.STM]...))
        $multiply
        $(Expr(:block, [instantiate(score_store, :i => i, :j => j) for i in 1:p.STM]...))
    end : nothing
    qk_product = attention_product(qk, score_body(qk, direct_query); hold_a = hold_query, finish_column)
    pv_product = attention_product(pv, output_body(pv); hold_a = hold_query)
    query_fragments = direct_query ? qk_product.setup : hold_query ? quote
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(qk_product.setup)
        # FlashAttention-2's Share_Q_K_smem trait. The query fragments
        # outlive the shared tile, which the first key copy can now reuse.
        KI.barrier(KI.LOCAL_MEM_FENCE)
    end : nothing
    block(ragged, after_scores = nothing, after_softmax = nothing) = quote
        $(score_columns ? nothing : fragments(scores, p.STM, p.STN))
        $(qk_product.multiply)
        $(score_columns ? nothing : fragments(score_store, p.STM, p.STN))
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $after_scores
        $(staged ? :(scale_changed = false) : nothing)
        $(softmax_expr(P, ragged, MASKED, qe; track_rescale = staged, rounded_scores))
        $(staged ? :(rescale_needed = KI.sub_group_any(scale_changed)) : nothing)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $after_softmax
        $(pv_product.setup)
        $rescale
        $(pv_product.multiply)
        KI.barrier(KI.LOCAL_MEM_FENCE)
    end
    prefetch_key(key) = quote
        tn = $key
        $(kmain.setup)
        $(Expr(:block, kmain.fetches...))
    end
    prefetch_loop = quote
        if kb0 <= key_stop - $I($BNk)
            $(prefetch_key(:kb0))
            while kb0 <= key_stop - $I($BNk)
                off = $I(0)
                $(Expr(:block, kmain.stores...))
                kfv = kb0
                $(Expr(:block, vmain.fetches...))
                # V is still in registers. The fence orders the K tile in
                # shared memory, so the global V loads can start before it.
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(block(false, quote
                    offv = $I(0)
                    $(Expr(:block, vmain.stores...))
                end, quote
                    # The next K tile and completed P can overlap. Delay K's
                    # register lifetime until softmax has consumed the scores.
                    next_key = kb0 + $I($BNk)
                    if next_key <= key_stop - $I($BNk)
                        $(prefetch_key(:next_key))
                    end
                end))
                kb0 += $I($BNk)
            end
        end
    end
    copy_loop = quote
        while kb0 <= key_stop - $I($BNk)
            tn = kb0
            $(copy_block(kmain, :off, I))
            kfv = kb0
            $(Expr(:block, vmain.fetches...))
            offv = $I(0)
            $(Expr(:block, vmain.stores...))
            KI.barrier(KI.LOCAL_MEM_FENCE)
            $(block(false))
            kb0 += $I($BNk)
        end
    end
    tail = ke ? nothing : let vtail = value_copy(Residue())
        quote
        if kb0 < key_stop
            tn = kb0
            $(copy_block(key_copy(Residue()), :off, I))
            kfv = kb0
            $(hold_query ? quote
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(vtail.setup)
                $(Expr(:block, vtail.fetches...))
                $(block(true, quote
                    offv = $I(0)
                    $(Expr(:block, vtail.stores...))
                end))
            end : quote
                $(copy_block(vtail, :offv, I))
                KI.barrier(KI.LOCAL_MEM_FENCE)
                $(block(true))
            end)
        end
        end
    end
    split_setup = SPLIT ? quote
        chunk, split_div, plane, nvalues, heads = shape[$(length(ATTENTION_SHAPE) + 1)]
        g, split = griddivrem(g, split_div)
        key_start = split * chunk
        key_stop = key_start + min(chunk, Lk - key_start)
    end : quote
        key_start = $I(0)
        key_stop = Lk
    end
    finish = SPLIT ? quote
        split_base = $AI(split) * $AI(plane)
        obase += split_base
        stats_base = split_base + nvalues + 2 * (q0 + (b * heads + h) * Lq)
        $(attention_statistics_expr(P))
    end : quote
        $(normalizer_expr(P))
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(staged ? nothing : rescale)
    end
    qa_elements, kb_elements = plan_smem_len(qk, :A), plan_smem_len(qk, :B)
    vb_elements = plan_smem_len(pv, :B)
    # IREE's GPUReuseSharedMemoryAllocs rule: the Q, K and V shared
    # allocations have disjoint live ranges in the pipelined schedule.
    q_storage = hold_query ? max(direct_query ? 0 : qa_elements, kb_elements, vb_elements) : qa_elements
    quote
        sA = KI.localmemory($st, Val(($q_storage,)))
        sB = $(hold_query ? :sA : :(KI.localmemory($st, Val(($kb_elements,)))))
        sP = KI.localmemory($st, Val(($(plan_smem_len(pv, :A)),)))
        sV = $(hold_query ? :sA : :(KI.localmemory($st, Val(($vb_elements,)))))
        sS = KI.localmemory(Float32, Val(($score_elements,)))
        sR = KI.localmemory(Float32, Val(($BM,)))
        $(Expr(:block, [:($n = shape[$i]) for (i, n) in enumerate(ATTENTION_SHAPE)]...))
        tid = $(staged ? :((KI.get_sub_group_local_id() - 1) % $I) : :((KI.get_local_id().x - 1) % $I))
        g = (KI.get_group_id().x - 1) % $I
        $split_setup
        gq, nb = griddivrem(g, nn)
        hb, qb = griddivrem(gq, nq)
        b, h = griddivrem(hb, nh)
        q0 = qb * $I($BM); n0 = nb * $I($BNv)
        s, lane = $(staged ? :(($I(0), tid)) : :(divrem(tid, $I($L))))
        am = (s % $I($(p.WM))) * $I($(p.STM * atom_m(AT))); an = $I(0)
        $lanesetup
        rg, part = divrem(tid, $I($lanes)); c0 = part * $I($cpl)
        # The first product's operands in the GEMM's names (A rows queries, B rows keys,
        # K the head); the second's B, V, renamed by `value_program`.
        A = q; ao = $AI(qo) + $AI(h) * $AI(qsh) + $AI(b) * $AI(qsb); ar = qsl; ac = qse; tm = q0; M = Lq; K = E
        B = k; bo = $AI(ko) + $AI(h) * $AI(ksh) + $AI(b) * $AI(ksb); bc = ksl; br = kse; N = Lk
        vbo = $AI(vo) + $AI(h) * $AI(vsh) + $AI(b) * $AI(vsb); vbc = vse; vbr = vsl
        mbase = $AI(mo) + $AI(h) * $AI(msh) + $AI(b) * $AI(msb)
        kf = $I(0)
        $(direct_query ? nothing : copy_block(query, :off, I))
        $query_fragments
        $(fragments(renamed(zero_expr(AT, pt), :c_i_j, :o_i_j), pp.STM, pp.STN))
        $(Expr(:block, [:($(Symbol(:mrow_, q)) = -floatmax(Float32); $(Symbol(:lrow_, q)) = 0f0) for q in 1:rpt]...))
        $(vmain.setup)
        kb0 = key_start
        $(hold_query ? prefetch_loop : copy_loop)
        $tail
        obase = $AI(oo) + $AI(h) * $AI(osh) + $AI(b) * $AI(osb)
        $finish
        $output
        return nothing
    end
end

"""The attention kernel of plan `Plan`: copy addressing (`UQ`, `UK`, `UV`), address index
type, bounded offset types, output stores and 16-byte copies (`VQ`, `VK`, `VV`) as the host
proved them ([`attention_body`](@ref))."""
struct AttentionKernel{Plan,UQ,UK,UV,AI,BO,VO,VQ,VK,VV,Split,HoldQuery,DirectQuery} <: Function end

@generated function (::AttentionKernel{P,UQ,UK,UV,AddressIndex,BO,VO,VQ,VK,VV,Split,HoldQuery,DirectQuery})(out, q, k, v, mask, shape, scale::S) where {P,UQ,UK,UV,AddressIndex,BO,VO,VQ,VK,VV,Split,HoldQuery,DirectQuery,S}
    quote
        AI = $AddressIndex
        $(attention_body(P, UQ, UK, UV, AddressIndex, BO, VO, VQ, VK, VV,
                         eltype(q), eltype(k), eltype(v), eltype(out), mask !== Nothing, Split;
                         rounded_scores = S === RoundedScoreScale, hold_query = HoldQuery,
                         direct_query = DirectQuery))
    end
end

# Workgroup-scope lowering of the same fused products and online softmax.
# Tensor layouts carry the global strides, and converting the probability
# accumulator to a MatrixA fragment connects the products without shared memory.
struct WorkgroupAttentionKernel{Spec,ExactKeys} <: Function end

@inline attention_tensor(rows, columns, stride) = Shaders.tensor_setstride(
    Shaders.tensor_setdim(Shaders.tensor_layout(Val(2), Val(Shaders.TENSOR_CLAMP_CONSTANT)),
                          (rows, columns)),
    (stride, Int32(1)))
@inline attention_slice(layout, row, rows, columns) =
    Shaders.tensor_slice(layout, (row, Int32(0)), (Int32(rows), Int32(columns)))
@inline function attention_address(x, (offset, _, head, batch), h, b)
    UInt64(pointer(x)) + ((UInt64(offset) - 1) + UInt64(h) * UInt64(head) +
                          UInt64(b) * UInt64(batch)) * UInt64(sizeof(eltype(x)))
end

score_initial(::UInt32, ::UInt32, ::Float32) = -floatmax(Float32)
score_tail(::UInt32, col::UInt32, x::Float32, scale::Float32, valid::UInt32) =
    col < valid ? x * scale : -floatmax(Float32)
score_max(::UInt32, ::UInt32, x::Float32, y::Float32) = max(x, y)
score_exp2diff(::UInt32, ::UInt32, x::Float32, y::Float32) = exp2(x - y)
score_reciprocal(::UInt32, ::UInt32, x::Float32) = iszero(x) ? 0f0 : inv(x)
row_broadcast(x::Float32, ::Float32) = x

@inline function workgroup_attention_step(
    q, k, v, key_address, value_address, key_layout, value_layout,
    start, scale, maxima, sums, acc, tail::Val{Tail}, valid, ::Val{S},
) where {Tail,S}
    M, N, K, V = S.rows, S.keys, S.depth, S.values
    WM = Shaders.WorkgroupMatrix
    Score = WM{Float32,M,N,Accumulator}
    Out = WM{Float32,M,V,Accumulator}
    row = Val(Shaders.CoopMatReduce.Row)
    transpose = Shaders.tensor_view(Val(2), Val((1, 0)))

    k = Shaders.tensor_load(k, key_address, attention_slice(key_layout, start, N, K), transpose)
    scores = Shaders.coopmat_muladd(q, k, Shaders.coopmat_zero(Score))
    scores = Tail ? Shaders.coopmat_perelement(score_tail, scores, scale, valid) :
                    Shaders.coopmat_mul(scores, scale)
    tile_max = Shaders.coopmat_reduce(max, Score, scores, row)
    new_max = Shaders.coopmat_perelement(score_max, maxima, tile_max)
    rescale = Shaders.coopmat_perelement(score_exp2diff, maxima, new_max)
    probabilities = Shaders.coopmat_perelement(score_exp2diff, scores, new_max)
    tile_sum = Shaders.coopmat_reduce(+, Score, probabilities, row)
    sums = Shaders.coopmat_add(Shaders.coopmat_mul(sums, rescale), tile_sum)

    output_scale = N == V ? rescale : Shaders.coopmat_reduce(row_broadcast, Out, rescale, row)
    acc = Shaders.coopmat_mul(acc, output_scale)
    p = Shaders.coopmat_convert(WM{Float16,M,N,MatrixA}, probabilities)
    v = Shaders.tensor_load(v, value_address, attention_slice(value_layout, start, N, V))
    return new_max, sums, Shaders.coopmat_muladd(p, v, acc)
end

function (::WorkgroupAttentionKernel{S,ExactKeys})(out, q, k, v, shape, scale) where {S,ExactKeys}
    Lq, Lk, E, Ev, qs, ks, vs, os, nq, nh = shape
    M, N, K, V = S.rows, S.keys, S.depth, S.values
    group = (KI.get_group_id().x - 1) % Int32
    batchhead, block = griddivrem(group, nq)
    b, h = griddivrem(batchhead, nh)
    start = block * Int32(M)

    WM = Shaders.WorkgroupMatrix
    Score = WM{Float32,M,N,Accumulator}
    Out = WM{Float32,M,V,Accumulator}
    qa, ka, va, oa = map(x -> attention_address(x[1], x[2], h, b), ((q, qs), (k, ks), (v, vs), (out, os)))
    qlayout = attention_tensor(Lq, E, qs[2])
    klayout = attention_tensor(Lk, E, ks[2])
    vlayout = attention_tensor(Lk, Ev, vs[2])
    olayout = attention_tensor(Lq, Ev, os[2])
    q = Shaders.tensor_load(Shaders.coopmat_undef(WM{Float16,M,K,MatrixA}), qa,
                            attention_slice(qlayout, start, M, K))
    k = Shaders.coopmat_undef(WM{Float16,K,N,MatrixB})
    v = Shaders.coopmat_undef(WM{Float16,N,V,MatrixB})
    maxima = Shaders.coopmat_perelement(score_initial, Shaders.coopmat_zero(Score))
    sums = Shaders.coopmat_zero(Score)
    acc = Shaders.coopmat_zero(Out)
    key = Int32(0)
    while key <= Lk - Int32(N)
        maxima, sums, acc = workgroup_attention_step(q, k, v, ka, va, klayout, vlayout,
            key, scale, maxima, sums, acc, Val(false), UInt32(N), Val(S))
        key += Int32(N)
    end
    if !ExactKeys && key < Lk
        maxima, sums, acc = workgroup_attention_step(q, k, v, ka, va, klayout, vlayout,
            key, scale, maxima, sums, acc, Val(true), UInt32(Lk - key), Val(S))
    end
    rowsums = N == V ? sums : Shaders.coopmat_reduce(row_broadcast, Out, sums, Val(Shaders.CoopMatReduce.Row))
    output = Shaders.coopmat_mul(acc, Shaders.coopmat_perelement(score_reciprocal, rowsums))
    result = eltype(out) === Float32 ? output : Shaders.coopmat_convert(WM{Float16,M,V,MatrixA}, output)
    Shaders.tensor_store(result, oa, attention_slice(olayout, start, M, V))
    return nothing
end

# ── host ─────────────────────────────────────────────────────────────────────

"The extents of an attention operand of up to four dimensions, unit extents past its rank."
dims4(x) = ndims(x) <= 4 ? (size(x)..., ntuple(_ -> 1, 4 - ndims(x))...) :
    throw(DimensionMismatch("attention operands have at most four dimensions, (head, sequence, heads, batch)"))

"""
    attention_strides(x) -> (root, offset, strides)

The dense device array an attention operand reads, the 1-based offset of its first
element there and its four strides, in elements: a dense array, or strided views of one
(`SubArray`, `PermutedDimsArray`, reshapes), as `Base.strides` states them.
"""
function attention_strides(x::AbstractArray)
    root, offset = strided_root(x)
    st = strides(x)
    (root, offset, (st..., ntuple(_ -> 0, 4 - length(st))...))
end
function attention_strides(x::Union{Mantle.Buffer,Mantle.TransientBuffer,Mantle.ResourceView})
    st = Base.size_to_strides(1, size(x)...)
    return (x, 1, (st..., ntuple(_ -> 0, 4 - length(st))...))
end
strided_root(x::DenseArray) = (x, 1)
strided_root(x::Union{PermutedDimsArray,Base.ReshapedArray}) = strided_root(parent(x))
function strided_root(x::SubArray)
    root, offset = strided_root(parent(x))
    (root, offset + sum((first(i) - 1) * s for (i, s) in zip(parentindices(x), strides(parent(x))); init = 0))
end
strided_root(x::AbstractArray) =
    throw(ArgumentError("an attention operand is a dense device array or a strided view of one, not a $(typeof(x))"))

"""The contiguous dimension of an operand of strides `(head, sequence)` as the GEMM operand
it is: `head` the contiguous dimension a contiguous head gives, `sequence` the other."""
contiguous_dimension((sh, ss), head, sequence) = sh == 1 ? head : ss == 1 ? sequence : head

"""Whether an operand's copies may read 16-byte vectors and address them from one uniform
base ([`plan_copy_access`](@ref)), for every head and batch: their strides keep each
slab's start aligned too."""
function operand_access(copy, x, runtime, extent, ::Type{T}, slabs) where {T}
    wide, uniform = plan_copy_access(copy, x, runtime, extent, T)
    alignment = max(copy_alignment(copy), copy_width(copy) * sizeof(T))
    wide &= all(s -> (Int128(s) * sizeof(T)) % alignment == 0, slabs)
    (wide, wide && uniform)
end

"""Merge the split outputs using the two-pass reduction in llama.cpp's
`flash_attn_split_k_reduce.comp`. Maxima are in base 2, matching the key loop.
Each lane merges one output element, using the same weights across its row."""
function merge_attention!(out, partials, strides, dims, ::Val{I}) where {I}
    ne, nq, nh, nvalues, plane, splits = dims
    i = (KI.get_global_id().x - 1) % Int32
    if i < nvalues
        row, e = griddivrem(i, ne)
        stats = nvalues + 2 * row
        highest = -floatmax(Float32)
        @inbounds for split in Int32(0):(splits - Int32(1))
            highest = max(highest, partials[split * plane + stats + 1])
        end
        total, value = 0f0, 0f0
        @inbounds for split in Int32(0):(splits - Int32(1))
            base = split * plane
            weight = exp2(partials[base + stats + 1] - highest)
            total = muladd(weight, partials[base + stats + 2], total)
            value = muladd(weight, partials[base + i + 1], value)
        end
        slab, q = griddivrem(row, nq)
        b, h = griddivrem(slab, nh)
        off, (es, qs, hs, bs) = strides
        index = I(off) + I(e) * I(es) + I(q) * I(qs) + I(h) * I(hs) + I(b) * I(bs)
        @inbounds out[index] = ifelse(total > 0f0, value / total, 0f0)
    end
    return nothing
end

"""
    subgroup_attention_launches(plan, out, q, k, v, mask, scale, facts, workspace)

The launches of an [`AttentionPlan`](@ref): the operands' roots, offsets and strides, the
host proofs of their copies and of the output's matrix stores, and the grid of query
blocks, output head blocks, heads and batches. If the device needs more groups,
partition the keys into independent workgroups and merge their partials.
"""
function subgroup_attention_launches(P::AttentionPlan, out, q, k, v, mask, scale, facts, workspace;
                                   rounded_scores = false, hold_query = false)
    E, Lq, H, B = dims4(q); Lk = size(k, 2); Ev = size(v, 1)
    qt, pt = plan_tile(P.qk), plan_tile(P.pv)
    xq, xk, xv, xo = map(attention_strides, (q, k, v, out))
    xm = mask === nothing ? (nothing, 1, (0, 0, 0, 0)) : attention_strides(mask)
    mask === nothing || ((size(mask, 3) == 1 || H == 1) && (xm = (xm[1], xm[2], (xm[3][1], xm[3][2], 0, xm[3][4]))))
    mask === nothing || ((size(mask, 4) == 1 || B == 1) && (xm = (xm[1], xm[2], (xm[3][1], xm[3][2], xm[3][3], 0))))
    qe, ke, ee, ve = attention_exact(P)
    reason = Lq % bm(qt) != 0 && qe ? "queries" : Lk % bn(qt) != 0 && ke ? "keys" :
             E % bk(qt) != 0 && ee ? "head of q and k" : Ev % bn(pt) != 0 && ve ? "head of v" :
             E > bk(qt) ? "head of q and k longer than the plan's" : nothing
    reason === nothing || throw(UnsupportedPlan("the plan's tiles divide the $reason, this attention's do not"))
    all(x -> all(>=(0), x[3]), (xq, xk, xv, xo, xm)) || throw(UnsupportedPlan("attention operands need nonnegative strides"))
    shape_numbers(dst) = (Lq, Lk, E, Ev, (n for x in (xq, xk, xv, dst, xm) for n in (x[2], x[3]...))...)
    numbers = shape_numbers(xo)
    all(n -> n <= typemax(Int32), numbers) || throw(UnsupportedPlan("an attention extent, offset or stride exceeds Int32"))
    nn, nq = cld(Ev, bn(pt)), cld(Lq, bm(qt))
    groups = Int128(nn) * nq * H * B
    groups <= typemax(Int32) || throw(UnsupportedPlan("$groups attention workgroups exceed typemax(Int32)"))
    chunk, splits = workspace === nothing || nn != 1 ? (Lk, 1) :
        attention_key_partition(groups, Lk, bn(qt), facts.cores)
    rows = Int128(Lq) * H * B
    nvalues = rows * Ev
    # Keep every fp32 output plane 16-byte aligned for matrix stores.
    plane = cld(nvalues + 2 * rows, 4) * 4
    splits = plane * splits <= typemax(Int32) && chunk <= typemax(Int32) ? splits : 1
    original = xo
    if splits > 1
        partials = workspace((Int(plane), Int(splits)))
        xo = (partials, 1, (1, Ev, Ev * Lq, Ev * Lq * H))
        numbers = shape_numbers(xo)
    end
    AI = facts.address_index
    sq, sk, sv, so = xq[3], xk[3], xv[3], xo[3]
    VQ, UQ = operand_access(P.qk.copy_a, xq, (sq[2], sq[1]), (Lq, E), eltype(q), (sq[3], sq[4]))
    VK, UK = operand_access(P.qk.copy_b, xk, (sk[2], sk[1]), (Lk, E), eltype(k), (sk[3], sk[4]))
    VV, UV = operand_access(P.pv.copy_b, xv, (sv[1], sv[2]), (Ev, Lk), eltype(v), (sv[3], sv[4]))
    BO = Tuple{bounded_offset_type(min(bm(qt), Lq), min(bk(qt), E), (sq[2], sq[1]), sizeof(eltype(q))),
               bounded_offset_type(min(bn(qt), Lk), min(bk(qt), E), (sk[2], sk[1]), sizeof(eltype(k))),
               bounded_offset_type(min(bn(pt), Ev), min(bn(qt), Lk), (sv[1], sv[2]), sizeof(eltype(v)))}
    w = 16 ÷ sizeof(eltype(xo[1]))
    major = so[1] == 1 ? :k : so[2] == 1 ? :r : :none
    ld = major === :k ? so[2] : so[1]
    VO = major !== :none && Mantle.basealignment(xo[1]) >= 16 && (xo[2] - 1) % w == 0 && ld % w == 0 &&
         so[3] % w == 0 && so[4] % w == 0 ? major : :none
    if shared_matrix_operands(P.qk)
        VO = VO === :k && eltype(xo[1]) === Float16 && iseven(Ev) ? :pack_k : :none
    end
    shape = (map(Int32, numbers)..., Mantle.FastDiv32(nn), Mantle.FastDiv32(nq), Mantle.FastDiv32(H))
    score_scale = rounded_scores ? RoundedScoreScale(Float32(scale)) : Float32(scale) * Float32(log2(ℯ))
    if splits > 1
        shape = (shape..., (Int32(chunk), Mantle.FastDiv32(splits), Int32(plane), Int32(nvalues), Int32(H)))
    end
    direct_query = hold_query && !shared_matrix_operands(P.qk) && qe && ee && VQ && sq[1] == 1
    kernel = AttentionKernel{P,UQ,UK,UV,AI,BO,VO,VQ,VK,VV,splits > 1,hold_query,direct_query}()
    group = wgsize(qt)
    partial = KernelLaunch(kernel, (xo[1], xq[1], xk[1], xv[1], xm[1], shape, score_scale), Int(groups * splits) * group, group)
    splits == 1 && return (partial,)
    dims = (Mantle.FastDiv32(Ev), Mantle.FastDiv32(Lq), Mantle.FastDiv32(H),
            Int32(nvalues), Int32(plane), Int32(splits))
    strides = (Int32(original[2]), map(Int32, original[3]))
    merge = KernelLaunch(merge_attention!, (original[1], xo[1], strides, dims, Val(AI)),
                         Int(nvalues), min(register_lanes(facts), facts.workgrouplimit))
    return (partial, merge)
end

"""
    attention!(out, q, k, v; scale = 1/sqrt(size(q, 1)), mask = nothing, rounded_scores = false) -> out

`out[:, i, h, b] = Σ_j softmax_j(scale q[:, i, h, b]ᵀ k[:, j, h, b] + mask[j, i, h, b]) v[:, j, h, b]`
on the operands' device: `q` is `(E, Lq, H, B)`, `k` `(E, Lk, H, B)`, `v` and `out`
`(Ev, Lk, H, B)` and `(Ev, Lq, H, B)`, trailing dimensions optional; `mask`, added to
the scaled scores, `(Lk, Lq)` with heads and batches of 1 or `H` and `B`. A row whose
every score is -Inf is zero. The device's derived plan runs FlashAttention-2's online
softmax, with an additional merge when the plan partitions the key axis. Half inputs on
matrix atoms accumulate in fp32.
Operands are dense device arrays or strided views of one; `out` must not alias them.

`rounded_scores` rounds the dot product, scaled score and masked score to
Float16 before the online softmax, as in exports with those explicit casts.
"""
function attention!(out, q, k, v; scale = nothing, mask = nothing, rounded_scores::Bool = false,
                    required::Bool = true, pipelined_seeds = nothing, shared_vector_bytes = 16,
                    workgroup_only::Bool = false)
    outshape = check_attention(out, q, k, v, mask)
    any(iszero, outshape) && return out
    root = first(attention_strides(out))
    dev = Mantle.readbackdevice(root)
    workspace = dims -> KI.allocate(dev, Float32, dims...)
    launches = attention_launches(dev, out, q, k, v, mask, scale;
                                  workspace, rounded_scores, required, pipelined_seeds, shared_vector_bytes, workgroup_only)
    launches === nothing && return nothing
    Mantle.runlaunches!(dev, launches)
    return out
end

"""
    attention_dispatch!(graph, out, q, k, v; name, scale = nothing, mask = nothing, rounded_scores = false)

Declare [`attention!`](@ref) in a Mantle graph using the same derived plan.
Returns the output on success or `nothing` when the device has no legal schedule.
"""
function attention_dispatch!(graph, out, q, k, v; name, scale = nothing, mask = nothing,
                             staged_only = false, rounded_scores::Bool = false, pipelined_seeds = nothing,
                             shared_vector_bytes = 16)
    outshape = check_attention(out, q, k, v, mask)
    any(iszero, outshape) && return out
    workspace = dims -> Mantle.Transient.Buffer(graph, Float32, dims)
    launches = attention_launches(graph.dev, out, q, k, v, mask, scale; required = false, workspace,
                                 staged_only, rounded_scores, pipelined_seeds, shared_vector_bytes)
    launches === nothing && return nothing
    Mantle.dispatchlaunches!(graph, launches; name)
    return out
end

function check_attention(out, q, k, v, mask)
    E, Lq, H, B = dims4(q); Ek, Lk, Hk, Bk = dims4(k); Ev, Lv, Hv, Bv = dims4(v)
    (Ek, Hk, Bk) == (E, H, B) && (Lv, Hv, Bv) == (Lk, H, B) && dims4(out) == (Ev, Lq, H, B) ||
        throw(DimensionMismatch("attention needs q (E, Lq, H, B), k (E, Lk, H, B), v (Ev, Lk, H, B) and out (Ev, Lq, H, B); " *
                                "got $(size(q)), $(size(k)), $(size(v)) and $(size(out))"))
    if mask !== nothing
        eltype(mask) <: AbstractFloat || throw(ArgumentError("an attention mask is added to the scores: floating point, not $(eltype(mask))"))
        m = dims4(mask)
        m[1:2] == (Lk, Lq) && m[3] in (1, H) && m[4] in (1, B) ||
            throw(DimensionMismatch("an attention mask is (Lk, Lq) with heads and batches of 1, H or B; got $(size(mask))"))
    end
    return (Ev, Lq, H, B)
end

"""A tensor slice needs a 16-byte aligned slab base, a contiguous head, and a
row stride whose in-bounds offsets fit the tensor instruction's index type."""
function tensor_attention_layout(x, n, e, ::Type{T}) where {T}
    root, offset, (head, seq, hs, bs) = x
    head == 1 && seq >= e && offset > 0 && hs >= 0 && bs >= 0 || return false
    max(offset, seq, hs, bs, n, e) <= typemax(Int32) || return false
    Int128(n - 1) * seq + e - 1 <= typemax(Int32) || return false
    align = 16 ÷ sizeof(T)
    Mantle.basealignment(root) >= 16 && all(s -> s % align == 0, (offset - 1, hs, bs))
end

function workgroup_attention_launch(dev, facts, op, dims, xq, xk, xv, xo, scale)
    isempty(facts.wggran) && return nothing
    Shaders.supports_tensor_addressing(dev) && Shaders.supports_coopmat_reduce(dev) &&
        Shaders.supports_coopmat_perelement(dev) && Shaders.supports_coopmat_convert(dev) || return nothing
    H, B = dims
    spec = workgroup_attention_spec(op, facts, Int128(H) * B)
    spec === nothing && return nothing
    layouts = ((xq, op.Lq, op.E, op.Tq), (xk, op.Lk, op.E, op.Tk),
               (xv, op.Lk, op.Ev, op.Tv), (xo, op.Lq, op.Ev, op.To))
    all(x -> tensor_attention_layout(x...), layouts) || return nothing
    nq = cld(op.Lq, spec.rows)
    groups = Int128(nq) * H * B
    groups <= typemax(Int32) || return nothing
    slab(x) = map(Int32, (x[2], x[3][2:4]...))
    shape = (Int32(op.Lq), Int32(op.Lk), Int32(op.E), Int32(op.Ev),
             slab(xq), slab(xk), slab(xv), slab(xo), Mantle.FastDiv32(nq), Mantle.FastDiv32(H))
    args = (xo[1], xq[1], xk[1], xv[1], shape, Float32(scale) * Float32(log2(ℯ)))
    kernel = WorkgroupAttentionKernel{spec,op.Lk % spec.keys == 0}()
    return KernelLaunch(kernel, args, Int(groups) * spec.threads, spec.threads)
end

function attention_launches(dev, out, q, k, v, mask, scale; required = true, workspace = nothing,
                            staged_only = false, rounded_scores = false, pipelined_seeds = nothing,
                            shared_vector_bytes = 16, workgroup_only = false)
    E, Lq, H, B = dims4(q)
    Lk = size(k, 2)
    Ev = size(v, 1)
    facts = Mantle.caps(dev)
    xq, xk, xv = map(attention_strides, (q, k, v))
    sq, sk, sv = xq[3], xk[3], xv[3]
    layouts = (contiguous_dimension(sq, :k, :r), contiguous_dimension(sk, :k, :r), contiguous_dimension(sv, :r, :k))
    op = AttentionOperation(Lq, Lk, E, Ev, eltype(q), eltype(k), eltype(v), eltype(out), layouts, mask !== nothing)
    rounded_scores && mask === nothing && throw(ArgumentError("rounded attention scores require an additive mask"))
    scale = something(scale, inv(sqrt(Float32(E))))
    if workgroup_only
        launch = workgroup_attention_launch(dev, facts, op, (H, B), xq, xk, xv, attention_strides(out), scale)
        return launch === nothing ? nothing : (launch,)
    end
    staged = staged_matrix_facts(dev, facts)
    if staged !== nothing
        spec = tuned_staged_attention_spec(dev, op, staged, H, B)
        spec === nothing ||
            return subgroup_attention_launches(build(spec, op), out, q, k, v, mask, scale, staged, workspace;
                                               rounded_scores)
    end
    staged_only && return nothing
    shuffles = KI.supports_shuffle(dev, Float32)
    if pipelined_seeds !== nothing && Mantle.syncbackend(dev) isa Mantle.VulkanAPI
        compact = shared_vector_bytes == 8
        spec = find_attention_spec(op, facts; shuffles, seeds = pipelined_seeds, reuse_promotions = compact)
        if spec !== nothing && spec.contract isa StridedOperands
            return subgroup_attention_launches(build(spec, op; compact), out, q, k, v, mask, scale, facts, workspace;
                                               rounded_scores, hold_query = true)
        end
    end
    if !isempty(facts.wggran)
        launch = workgroup_attention_launch(dev, facts, op, (H, B), xq, xk, xv, attention_strides(out), scale)
        launch === nothing || return (launch,)
    end
    spec = required ? attention_spec(op, facts; shuffles) : find_attention_spec(op, facts; shuffles)
    spec === nothing && return nothing
    plan = build(spec, op)
    return subgroup_attention_launches(plan, out, q, k, v, mask, scale, facts, workspace; rounded_scores)
end
