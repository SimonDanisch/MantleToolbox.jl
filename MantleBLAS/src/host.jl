# ── host side ────────────────────────────────────────────────────────────────

contiguous(rs, cs) = rs == 1 ? :r : cs == 1 ? :k : :none

"""Whether 16-byte loads along an operand's unit-stride dimension stay aligned: base
16-byte aligned, zero-based offset and the other stride multiples of the chunk."""
function wideok(x, (unit, other))
    V = 16 ÷ sizeof(eltype(x[1]))
    unit == 1 && (x[2] - 1) % V == 0 && other % V == 0 && Mantle.basealignment(x[1]) >= 16
end

"""
    launch(cfg, C, A, B; α=1, β=0, bias=nothing, epi=identity) -> ArrayLaunch

`C = epi.(α * A * B + β * C .+ bias)` with config `cfg`. Operand offsets and strides
from `gemmstrides`; `EXACT` configs require exact tiles (checked here). `static` compiles
the kernel for this one shape and these strides.
"""
function launch(cfg::Type{<:Config}, C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity,
                static::Bool = false)
    p = params(cfg)
    a = gemmstrides(A); b = gemmstrides(B); c = gemmstrides(C)
    M, K = size(A); N = size(B, 2)
    I = p.I
    la = contiguous(a[3], a[4]); lb = contiguous(b[4], b[3])   # B's rows are n: stride b[4]
    la === :none && (la = :r); lb === :none && (lb = :k)
    if p.EXACT
        (M % bm(cfg) == 0 && N % bn(cfg) == 0 && K % bk(cfg) == 0) ||
            throw(ArgumentError("$(M)x$(N)x$(K) does not tile exactly by $(bm(cfg))x$(bn(cfg))x$(bk(cfg))"))
    end
    p.AT === Coop && p.EXACT && !iszero(β) &&
        throw(ArgumentError("an exact cooperative-matrix config does not read C (β = $β)"))
    va = la === vecdim(p.AT, Val(:A)) && wideok(a, la === :r ? (a[3], a[4]) : (a[4], a[3]))
    vb = lb === vecdim(p.AT, Val(:B)) && wideok(b, lb === :r ? (b[4], b[3]) : (b[3], b[4]))
    nblk = cld(M, bm(cfg)) * cld(N, bn(cfg))
    # gemmstrides' offsets are 1-based: element (i, j), from 0, at base[o + i*rs + j*cs]
    # `static`: the shape and strides as `Val`s, one kernel per shape (see the kernel)
    shape = (M, N, K, c[2], c[3], c[4], a[2], a[3], a[4], b[2], b[3], b[4])
    args = (c[1], a[1], b[1], bias, epi, Val(la), Val(lb), Val(va), Val(vb),
            (static ? map(x -> Val(I(x)), shape) : map(I, shape))..., Float32(α), Float32(β))
    return ArrayLaunch(GemmKernel{cfg}(), args, nblk * wgsize(cfg), wgsize(cfg))
end
