# ── host side ────────────────────────────────────────────────────────────────

contiguous(rs, cs) = rs == 1 ? :r : cs == 1 ? :k : :none

function checkdims(C, A, B)
    M, K = size(A); N = size(B, 2)
    size(B, 1) == K && size(C) == (M, N) || throw(DimensionMismatch(
        "GEMM needs A[M,K], B[K,N], C[M,N]; got $(size(A)), $(size(B)), $(size(C))"))
    return M, N, K
end

"""Whether 16-byte loads along an operand's unit-stride dimension stay aligned: base
16-byte aligned, zero-based offset and the other stride multiples of the chunk."""
function wideok(x, (unit, other))
    V = 16 ÷ sizeof(eltype(x[1]))
    unit == 1 && (x[2] - 1) % V == 0 && other % V == 0 && Mantle.basealignment(x[1]) >= 16
end

# The tile mapping's run-time divisors (`grid_tile`): `tiles` output tiles per split, `rows`
# tiles per group of G column blocks, and the last group's width `tail`, in 1:G. The kernel
# divides grid indices, below `splits * tiles`, by them with `griddivrem`, exact for
# dividends and divisors up to typemax(Int32) (`I` converts the divisors, checked). An
# empty grid runs no workgroup, and its divisors are 1.
function grid_divisors(plan, M, N, splits)
    G = traversal_params(plan.traversal).group; tile = plan_tile(plan)
    nbm = cld(M, bm(tile)); nbn = cld(N, bn(tile))
    Int128(splits) * nbm * nbn <= typemax(Int32) || throw(ArgumentError(
        "$(splits) splits of $(nbm)x$(nbn) tiles exceed typemax(Int32) workgroups"))
    return map(x -> max(x, 1), (nbm * nbn, G * nbm, nbn - G * (cld(nbn, G) - 1)))
end

"""
    bounded_offsets(tile, (M, N, K), a, b, c, Ta, Tb, Tc) -> Tuple{UA,UB,UC}

The [`bounded_offset_type`](@ref)s of a launch's guarded copies of A and of B, an R x BK
block each, and of C's BM x BN edge tiles (`gemmstrides` tuples `a`, `b`, `c`), from the
part of each inside its operand, as a tuple type. An exact configuration has no bounded
accesses.
"""
bounded_offsets(tile, (M, N, K), a, b, c, Ta, Tb, Tc) = isexact(tile) ? Tuple{UInt32,UInt32,UInt32} :
    Tuple{bounded_offset_type(min(bm(tile), M), min(bk(tile), K), (a[3], a[4]), sizeof(Ta)),
          bounded_offset_type(min(bn(tile), N), min(bk(tile), K), (b[4], b[3]), sizeof(Tb)),
          bounded_offset_type(min(bm(tile), M), min(bn(tile), N), (c[3], c[4]), sizeof(Tc))}

"""`C = epi.(α * Σ_s P[:, :, s] + β * C .+ bias)`: the end of a split-K product, the bias
along C's dimension `biasdim` ([`bias_index`](@ref)). `rows` is C's row count M as a divisor."""
function splitk_reduce!(C, P, bias, biasdim, epi, rows::Mantle.FastDiv32, N::Int32, S::Int32, co, cr, cc, α::Float32, β)
    M = rows.d % Int32
    idx = (KI.get_global_id().x - 1) % Int32
    if idx < M * N
        j, i = griddivrem(idx, rows)
        v = 0f0
        s = Int32(0)
        while s < S
            @inbounds v += P[idx + s * M * N + Int32(1)]
            s += Int32(1)
        end
        ci = co + i * cr + j * cc
        @inbounds C[ci] = outval(C, ci, v, α, β, bias, bias_index(biasdim, i, j), epi)
    end
    return nothing
end

"""The launch summing a split-K product's `partials` into `C`, a matrix or its
`gemmstrides` tuple `(base, offset, row stride, column stride)`."""
reduce_launch(C::AbstractArray, partials; kwargs...) = reduce_launch(gemmstrides(C), partials; kwargs...)
function reduce_launch(c::Tuple, partials; α = 1f0, β = 0f0, bias = nothing, biasdim = Val(1), epi = identity)
    M, N, S = size(partials)
    # The kernel's Int32 indices, the element below M * N it divides by M included, run
    # over all planes; an empty C runs no workgroup.
    Int128(M) * N * S <= typemax(Int32) || throw(ArgumentError("split partials of $(M)x$(N)x$(S) exceed 32-bit indices"))
    args = (c[1], partials, bias, biasdim, epi, Mantle.FastDiv32(Int32(max(M, 1))), Int32(N), Int32(S), Int32(c[2]), Int32(c[3]), Int32(c[4]), Float32(α), epilogue_beta(Float32(β)))
    return KernelLaunch(splitk_reduce!, args, M * N, 256)
end
