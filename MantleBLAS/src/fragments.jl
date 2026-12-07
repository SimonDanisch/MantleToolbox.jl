# ── per-atom fragment code ───────────────────────────────────────────────────

# Each returns an expression; `i`/`j` are the atom's index within the subgroup, `kt` the
# atom step within the K block, `oA`/`oB` the shared buffer's offset. Names: fragments
# `a_i`, `b_j`, accumulator `c_i_j`. Tuples are spelled out: a generated body may not
# hold closures.
function zero_expr(::Type{<:RegisterTile{TM,TN}}, cfg) where {TM,TN}
    :(c_i_j = $(Expr(:tuple, ntuple(_ -> 0f0, TM * TN)...)))
end
function load_a_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :A); I = params(cfg).I; l = shared_layout(cfg, Val(:A))
    rows = [:(@inbounds sA[$(shared_index(l, (:oA, :($I(1))),
                (:((am + $I((i - 1) * $(8TM)) + lr + $I($(8 * (t - 1)))) * $I($LD)), :($I(kt - 1)))))])
            for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :B); I = params(cfg).I; l = shared_layout(cfg, Val(:B))
    cols = [:(@inbounds sB[$(shared_index(l, (:oB, :($I(1))),
                (:((an + $I((j - 1) * $(8TN)) + lc * $I($TN) + $I($(u - 1))) * $I($LD)), :($I(kt - 1)))))])
            for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
@inline dot4(a::V4f, b::V4f, c::Float32) =
    muladd(a[1].value, b[1].value, muladd(a[2].value, b[2].value,
           muladd(a[3].value, b[3].value, muladd(a[4].value, b[4].value, c))))
@inline mma(::Type{FMA{TM,TN}}, a, b, c) where {TM,TN} =
    ntuple(q -> (t = (q - 1) % TM + 1; u = (q - 1) ÷ TM + 1; dot4(a[t], b[u], c[q])), Val(TM * TN))

function load_a_expr(::Type{AT}, cfg) where {TM,TN,AT<:OuterProduct{TM,TN}}
    LD = smem_ld(cfg, :A); I = params(cfg).I; l = shared_layout(cfg, Val(:A))
    rows = [:((@inbounds sA[$(shared_index(l, (:oA, :($I(1))), (:((am + $I((i - 1) * $(atom_m(AT))) + lr * $I($TM)) ÷ $I(4)),
                          :($I($(div(t - 1, 4)))), :($I(kt - 1) * $I($LD)))))])[$(mod(t - 1, 4) + 1)]) for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{AT}, cfg) where {TM,TN,AT<:OuterProduct{TM,TN}}
    LD = smem_ld(cfg, :B); I = params(cfg).I; l = shared_layout(cfg, Val(:B))
    cols = [:((@inbounds sB[$(shared_index(l, (:oB, :($I(1))), (:((an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN)) ÷ $I(4)),
                          :($I($(div(u - 1, 4)))), :($I(kt - 1) * $I($LD)))))])[$(mod(u - 1, 4) + 1)]) for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
@inline mma(::Type{<:OuterProduct{TM,TN}}, a, b, c) where {TM,TN} =
    ntuple(q -> (t = (q - 1) % TM + 1; u = (q - 1) ÷ TM + 1; muladd(a[t].value, b[u].value, c[q])), Val(TM * TN))

function zero_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    :(c_i_j = zero(AcceleratedMatrix{Float32,$M,$N,Accumulator}))
end
function load_a_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :A); I = params(cfg).I
    vecdim(cfg, Val(:A)) === :k && return :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) * $I($LD) +
        $I((kt - 1) * $(K ÷ sharedwidth(cfg))), $I($LD), Val(true)))
    :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) ÷ $I($(sharedwidth(cfg))) + $I((kt - 1) * $(K * LD)), $I($LD)))
end
function load_b_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :B); I = params(cfg).I
    vecdim(cfg, Val(:B)) === :r && return :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + (an + $I((j - 1) * $N)) ÷ $I($(sharedwidth(cfg))) +
        $I((kt - 1) * $(K * LD)), $I($LD), Val(true)))
    :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + $I((kt - 1) * $(K ÷ sharedwidth(cfg))) + (an + $I((j - 1) * $N)) * $I($LD), $I($LD)))
end
@inline mma(::Type{<:Cooperative}, a, b, c) = muladd(a, b, c)

"Scale an accumulator without spilling it for component indexing."
@inline function scale(c::AcceleratedMatrix{Float32,M,N,Accumulator}, α::Float32) where {M,N}
    return Mantle.coopmat_mul(c, α)
end

"""The launch's α when it is exactly one (the default and every split-K product): the
epilogue then multiplies by nothing. Its multiplies were 1% of the K32 reference plan
at 4096x4096x256 on gfx1151, where the epilogue is a large part of each tile's work."""
struct UnitScale end
@inline scale(c::AcceleratedMatrix{Float32,M,N,Accumulator}, ::UnitScale) where {M,N} = c
@inline Base.:*(v::Float32, ::UnitScale) = v
epilogue_scale(α::Float32) = α == 1f0 ? UnitScale() : α

# Epilogue of one output element: alpha, beta, row bias, conversion, then `epi`.
@inline function store_fragment!(C, off, ld, c::AcceleratedMatrix{Float32,M,N,Accumulator}, epi::F) where {M,N,F}
    m = convert(AcceleratedMatrix{eltype(C),M,N,Accumulator}, c)
    if F !== typeof(identity)
        n = coopmat_length(AcceleratedMatrix{eltype(C),M,N,Accumulator})
        for i in Int32(0):(n - Int32(1))
            m = coopmat_setcomp(m, i, epi(coopmat_getcomp(m, i)))
        end
    end
    copyto!(pointer(C), off, ld, m)
    return nothing
end

@inline function outval(C, ci, v::Float32, α, β, bias, i, epi)
    v = v * α
    iszero(β) || (v = muladd(Float32(@inbounds C[ci]), β, v))
    bias === nothing || (v += Float32(@inbounds bias[i + 1]))
    return epi(eltype(C)(v))
end

"""
    epilogue_expr(cfg, SO)

The tile's output: each accumulator fragment `c_i_j` stored by its atom's `store_expr`, or
through the shared staging tiles (`SO`, [`shared_store_expr`](@ref)). An inexact config
makes one uniform choice per tile: a tile its atom can store directly ([`direct_store`](@ref))
takes the same stores as an exact config, any other tile [`edge_store_expr`](@ref)'s
element stores, each guarded by C's bounds inside a loop that stays rolled. Unrolled, one
guarded store per element left LLVM's StructurizeCFG 1116 blocks and 5257 phis for a 256 x
128 register tile and took 178 s of its 182 s compile (Lava, LLVM 18, 2026-12-07).
"""
function epilogue_expr(cfg, SO)
    p = params(cfg)
    fragments(ex) = quote
        Base.Cartesian.@nexprs $(p.STN) j -> Base.Cartesian.@nexprs $(p.STM) i -> begin
            $ex
        end
    end
    SO && return fragments(shared_store_expr(cfg))
    p.EXACT && return fragments(store_expr(p.AT, cfg))
    quote
        if $(direct_store(p.AT, cfg))
            $(fragments(store_expr(p.AT, cfg)))
        else
            $(edge_store_expr(p.AT, cfg, fragments))
        end
    end
end

"""A loop of `body` over `i` in `0:n-1` (type `I`) that the compiler is told not to unroll."""
rolled_loop(i, n, I, body) = quote
    $i = $I(0)
    while $i < $I($n)
        $body
        $i += $I(1)
        $(Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"), 1)))
    end
end

# The tile row of element `t` (from 1) of a register-tile fragment's lane rows.
fragment_row(::Type{<:OuterProduct{TM}}, I, t) where {TM} = :(lr * $I($TM) + $t)
fragment_row(::Type{<:FMA}, I, t) = :(lr + $I(8) * $t)

"Whether a tile stores its fragments without guards: one whose output lies inside C."
direct_store(::Type{<:RegisterTile}, cfg) = :interior

function store_expr(::Type{AT}, cfg) where {TM,TN,AT<:RegisterTile{TM,TN}}
    p = params(cfg); I = p.I
    quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            q = (u - 1) * $TM + t
            gi = tm + am + $I((i - 1) * $(atom_m(AT))) + $(fragment_row(AT, I, :($I(t - 1))))
            gj = tn + an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I(u - 1)
            ci = co + gi * cr + gj * cc
            @inbounds C[ci] = outval(C, ci, c_i_j[q], α, β, bias, gi, epi)
        end
    end
end

"""The element stores of a register tile at C's edge: one rolled loop over the lane's
accumulator elements (`store_expr`'s output partition, every fragment's in one tuple),
each stored where it lies inside C."""
function edge_store_expr(::Type{AT}, cfg, fragments) where {TM,TN,AT<:RegisterTile{TM,TN}}
    p = params(cfg); I = p.I
    elements = Expr(:tuple, (:($(Symbol(:c_, i, :_, j))[$q]) for j in 1:p.STN for i in 1:p.STM for q in 1:TM * TN)...)
    body = quote
        q, f = splitidx(e, Val($(TM * TN)))
        t, u = splitidx(q, Val($TM))
        i, j = splitidx(f, Val($(p.STM)))
        gi = tm + am + i * $I($(atom_m(AT))) + $(fragment_row(AT, I, :t))
        gj = tn + an + j * $I($(atom_n(AT))) + lc * $I($TN) + u
        if (gi < M) & (gj < N)
            ci = co + gi * cr + gj * cc
            @inbounds C[ci] = outval(C, ci, edge[e + $I(1)], α, β, bias, gi, epi)
        end
    end
    quote
        edge = $elements
        $(rolled_loop(:e, TM * TN * p.STM * p.STN, I, body))
    end
end

function store_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    p = params(cfg); I = p.I
    quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        # α A B, then the bias as a stride-0 load down the tile's rows
        acc = scale(c_i_j, α)
        bias === nothing || (acc = Mantle.coopmat_add(acc, convert(AcceleratedMatrix{Float32,$M,$N,Accumulator}, AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}(bp, Int(gi0) + 1, 0))))
        store_fragment!(C, Int(co + gi0 + gj0 * cc), Int(cc), acc, epi)
    end
end

# A matrix store needs an interior tile that need not read C, with unit row stride and
# aligned columns, even where scalar stores would be legal (an offset view or an odd row
# count). Every term is uniform.
direct_store(::Type{<:Cooperative}, cfg) = (I = params(cfg).I; quote
    interior & iszero(β) & (cr == $I(1)) &
        ((co - $I(1)) % $I(16 ÷ sizeof(eltype(C))) == $I(0)) & (cc % $I(16 ÷ sizeof(eltype(C))) == $I(0))
end)

"""The element stores of a cooperative-matrix tile at C's edge: each fragment through its
subgroup's M x N scratch, then a rolled loop over its elements with the register tiles'
epilogue."""
function edge_store_expr(::Type{Cooperative{M,N,K}}, cfg, fragments) where {M,N,K}
    p = params(cfg); I = p.I
    body = quote
        e = lane + $I(32) * q
        er, ec = splitidx(e, Val($M))
        gi = gi0 + er; gj = gj0 + ec
        if (gi < M) & (gj < N)
            ci = co + gi * cr + gj * cc
            @inbounds C[ci] = outval(C, ci, sC[s * $I($(M * N)) + e + $I(1)], α, β, bias, gi, epi)
        end
    end
    fragments(quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        copyto!(sC, Int(s * $I($(M * N))) + 1, $M, c_i_j)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $(rolled_loop(:q, M * N ÷ 32, I, body))
        KI.barrier(KI.LOCAL_MEM_FENCE)
    end)
end

"""Fp32 scratch the epilogue needs, in bytes: one accumulator tile per subgroup for an
inexact cooperative-matrix config, nothing otherwise."""
scratch_bytes(cfg) = (p = params(cfg); p.AT <: Cooperative && !p.EXACT ? p.WM * p.WN * atom_m(p.AT) * atom_n(p.AT) * 4 : 0)

# Large matrix fragments cost many registers to address their scattered global
# stores. Once the main loop finishes, reuse the input tiles for dense fragments
# and let the whole workgroup copy contiguous vectors. No extra shared memory.
function shared_output(cfg, ::Type{T}, wide, K) where {T}
    p = params(cfg); AT = p.AT
    AT <: Cooperative || return false
    M, N = atom_m(AT), atom_n(AT)
    T === Float16 && wide && p.EXACT && p.STM == p.STN == 1 &&
        M * N >= 2048 && (M * N >= 4096 || K <= 1024) &&
        M % 8 == 0 && M * N % (8 * wgsize(cfg)) == 0 &&
        p.ST * (smem_len(cfg, :A) + smem_len(cfg, :B)) >= M * N ÷ sharedwidth(cfg)
end

@inline store16!(p::Ptr, v::U4) = Core.Intrinsics.pointerset(reinterpret(Ptr{U4}, p), v, 1, 16)
@inline store16!(p::Core.LLVMPtr, v::U4) = unsafe_store!(Mantle.retype_pointer(U4, p), v, 1, Val(16))
@inline store16!(p, v::U4) = unsafe_store!(Mantle.retype_pointer(U4, p), v)
@inline epivec(epi, v::V4h) = ntuple(i -> VecElement(Float16(epi(v[i].value))), Val(4))
@inline function store_half8!(C, ci, a::V4h, b::V4h, epi)
    a, b = epivec(epi, a), epivec(epi, b)
    v = Base.llvmcall("""
        %a = bitcast <4 x half> %0 to <2 x i32>
        %b = bitcast <4 x half> %1 to <2 x i32>
        %v = shufflevector <2 x i32> %a, <2 x i32> %b, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
        ret <4 x i32> %v
        """, U4, Tuple{V4h,V4h}, a, b)
    store16!(pointer(C, ci), v)
    return nothing
end

function shared_store_expr(cfg)
    p = params(cfg); I = p.I
    M, N = atom_m(p.AT), atom_n(p.AT)
    nt, ns = wgsize(cfg), p.WM * p.WN
    capacity = p.ST * (smem_len(cfg, :A) + smem_len(cfg, :B))
    width = sharedwidth(cfg)
    batch = maximum(b for b in 1:ns if ns % b == 0 && b * (M * N ÷ width) <= capacity)
    store = width == 8 ? quote
        @inbounds halves = vectors(Float16, sA[v + $I(1)])
        store_half8!(C, ci, halves[1], halves[2], epi)
    end : :(@inbounds store_half8!(C, ci, sA[v + $I(1)], sA[v + $I(2)], epi))
    quote
        for sw in $I(0):$I($(ns ÷ batch - 1))
            KI.barrier(KI.LOCAL_MEM_FENCE)
            if s ÷ $I($batch) == sw
                acc = scale(c_i_j, α)
                bias === nothing || (acc = Mantle.coopmat_add(acc,
                    convert(AcceleratedMatrix{Float32,$M,$N,Accumulator},
                        AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}(bp, Int(tm + am) + 1, 0))))
                copyto!(sA, $I(1) + (s % $I($batch)) * $I($(M * N ÷ width)), $I($(M ÷ width)),
                    convert(AcceleratedMatrix{Float16,$M,$N,Accumulator}, acc))
            end
            KI.barrier(KI.LOCAL_MEM_FENCE)
            for q in $I(0):$I($(batch * M * N ÷ (nt * 8) - 1))
                x = tid * $I(8) + q * $I($(nt * 8))
                ri, cj = x % $I($M), (x % $I($(M * N))) ÷ $I($M)
                sg = sw * $I($batch) + x ÷ $I($(M * N))
                gi = tm + (sg % $I($(p.WM))) * $I($M) + ri
                gj = tn + (sg ÷ $I($(p.WM))) * $I($N) + cj
                ci = co + gi + gj * cc
                v = x ÷ $I($width)
                $store
            end
        end
    end
end
