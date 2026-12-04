# ── per-atom fragment code ───────────────────────────────────────────────────

# Each returns an expression; `i`/`j` are the atom's index within the subgroup, `kt` the
# atom step within the K block, `oA`/`oB` the shared buffer's offset. Names: fragments
# `a_i`, `b_j`, accumulator `c_i_j`. Tuples are spelled out: a generated body may not
# hold closures.
function zero_expr(::Type{<:RegisterTile{TM,TN}}, cfg) where {TM,TN}
    :(c_i_j = $(Expr(:tuple, ntuple(_ -> 0f0, TM * TN)...)))
end
function load_a_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :A); I = params(cfg).I
    rows = [:(@inbounds sA[oA + $I(1) + (am + $I((i - 1) * $(8TM)) + lr + $I($(8 * (t - 1)))) * $I($LD) + $I(kt - 1)])
            for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :B); I = params(cfg).I
    cols = [:(@inbounds sB[oB + $I(1) + (an + $I((j - 1) * $(8TN)) + lc * $I($TN) + $I($(u - 1))) * $I($LD) + $I(kt - 1)])
            for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
@inline dot4(a::V4f, b::V4f, c::Float32) =
    muladd(a[1].value, b[1].value, muladd(a[2].value, b[2].value,
           muladd(a[3].value, b[3].value, muladd(a[4].value, b[4].value, c))))
@inline mma(::Type{FMA{TM,TN}}, a, b, c) where {TM,TN} =
    ntuple(q -> (t = (q - 1) % TM + 1; u = (q - 1) ÷ TM + 1; dot4(a[t], b[u], c[q])), Val(TM * TN))

function load_a_expr(::Type{OuterFMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :A); I = params(cfg).I
    rows = [:((@inbounds sA[oA + $I(1) + (am + $I((i - 1) * $(8TM)) + lr * $I($TM)) ÷ $I(4) +
                          $I($(div(t - 1, 4))) + $I(kt - 1) * $I($LD)])[$(mod(t - 1, 4) + 1)]) for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{OuterFMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :B); I = params(cfg).I
    cols = [:((@inbounds sB[oB + $I(1) + (an + $I((j - 1) * $(8TN)) + lc * $I($TN)) ÷ $I(4) +
                          $I($(div(u - 1, 4))) + $I(kt - 1) * $I($LD)])[$(mod(u - 1, 4) + 1)]) for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
@inline mma(::Type{OuterFMA{TM,TN}}, a, b, c) where {TM,TN} =
    ntuple(q -> (t = (q - 1) % TM + 1; u = (q - 1) ÷ TM + 1; muladd(a[t].value, b[u].value, c[q])), Val(TM * TN))

function zero_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    :(c_i_j = zero(AcceleratedMatrix{Float32,$M,$N,Accumulator}))
end
function load_a_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :A); I = params(cfg).I
    :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) ÷ $I(4) + $I((kt - 1) * $(K * LD)), $I($LD)))
end
function load_b_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :B); I = params(cfg).I
    :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + $I((kt - 1) * $(K ÷ 4)) + (an + $I((j - 1) * $N)) * $I($LD), $I($LD)))
end
@inline mma(::Type{<:Cooperative}, a, b, c) = muladd(a, b, c)

"Scale an accumulator without spilling it for component indexing."
@inline function scale(c::AcceleratedMatrix{Float32,M,N,Accumulator}, α::Float32) where {M,N}
    return Mantle.coopmat_mul(c, α)
end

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

function store_expr(::Type{AT}, cfg) where {TM,TN,AT<:RegisterTile{TM,TN}}
    p = params(cfg); I = p.I
    row = AT <: OuterFMA ? :(lr * $I($TM) + $I(t - 1)) : :(lr + $I(8 * (t - 1)))
    quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            q = (u - 1) * $TM + t
            gi = tm + am + $I((i - 1) * $(8TM)) + $row
            gj = tn + an + $I((j - 1) * $(8TN)) + lc * $I($TN) + $I(u - 1)
            if interior || ((gi < M) & (gj < N))
                ci = co + gi * cr + gj * cc
                @inbounds C[ci] = outval(C, ci, c_i_j[q], α, β, bias, gi, epi)
            end
        end
    end
end
function store_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    p = params(cfg); I = p.I
    direct = quote
        # α A B, then the bias as a stride-0 load down the tile's rows
        acc = scale(c_i_j, α)
        bias === nothing || (acc = Mantle.coopmat_add(acc, convert(AcceleratedMatrix{Float32,$M,$N,Accumulator}, AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}(bp, Int(gi0) + 1, 0))))
        store_fragment!(C, Int(co + gi0 + gj0 * cc), Int(cc), acc, epi)
    end
    p.EXACT && return quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        $direct
    end
    # An inexact config stores an interior tile directly when it need not read C; a tile
    # at the edge (or any tile with β) goes through the subgroup's M x N scratch, then
    # element by element with the FMA atom's epilogue. Both conditions are uniform.
    quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        if interior & iszero(β) & (cr == $I(1))
            $direct
        else
        copyto!(sC, Int(s * $I($(M * N))) + 1, $M, c_i_j)
        KI.barrier()
        Base.Cartesian.@nexprs $(M * N ÷ 32) q -> begin
            e = lane + $I(32) * $I(q - 1)
            er, ec = splitidx(e, Val($M))
            gi = gi0 + er; gj = gj0 + ec
            if (gi < M) & (gj < N)
                ci = co + gi * cr + gj * cc
                @inbounds C[ci] = outval(C, ci, sC[s * $I($(M * N)) + e + $I(1)], α, β, bias, gi, epi)
            end
        end
        KI.barrier()
        end
    end
end

"""Fp32 scratch the epilogue needs, in bytes: one accumulator tile per subgroup for an
inexact cooperative-matrix config, nothing otherwise."""
scratch_bytes(cfg) = (p = params(cfg); p.AT <: Cooperative && !p.EXACT ? p.WM * p.WN * atom_m(p.AT) * atom_n(p.AT) * 4 : 0)
