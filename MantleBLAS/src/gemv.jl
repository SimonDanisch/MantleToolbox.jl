# ── matrix-vector products ───────────────────────────────────────────────────

# `y = A x` for a column-major A (rows contiguous) is bandwidth: every element of A is read
# once. A lane owns 16 bytes of consecutive rows (8 fp16 or 4 fp32) and walks its range of
# K, one wide load of A and one broadcast element of x per column; workgroups split K so
# a few thousand rows still fill the device, and the split-K reduce applies the epilogue.

"""Rows a lane owns: one 16-byte load of A's elements."""
gemv_rows(::Type{T}) where {T} = 16 ÷ sizeof(T)

"""The rows' four-element vectors of one 16-byte load, as Float32."""
@inline gemv_lanes(::Type{Float32}, v::U4) = vectors(Float32, v)
@inline gemv_lanes(::Type{Float16}, v::U4) = (h = vectors(Float16, v); (tosmem(Float32, h[1]), tosmem(Float32, h[2])))

@generated function gemv_kernel!(P, A, x, ::Val{WG}, M::Int32, K::Int32, ao::Int32, ac::Int32, xo::Int32, xs::Int32,
                                 kchunk::Int32, nrb::Int32) where {WG}
    T = eltype(A); V = gemv_rows(T); W = V ÷ 4
    accs = [Symbol(:acc, w) for w in 1:W]
    quote
        tid = (KI.get_local_id().x - 1) % Int32
        sp, rb = divrem((KI.get_group_id().x - 1) % Int32, nrb)
        m0 = (rb * Int32($WG) + tid) * Int32($V)       # this lane's first row
        k0 = sp * kchunk; k1 = min(K, k0 + kchunk)
        $([:($a = (VecElement(0f0), VecElement(0f0), VecElement(0f0), VecElement(0f0))) for a in accs]...)
        if m0 + Int32($V) <= M
            pa = pointer(A, ao + m0 + k0 * ac)
            k = k0
            while k < k1
                @inbounds xk = Float32(x[xo + k * xs])
                parts = gemv_lanes($T, load16(pa))
                $([:($(accs[w]) = $(Expr(:tuple, [:(VecElement(muladd(parts[$w][$d].value, xk, $(accs[w])[$d].value))) for d in 1:4]...)))
                   for w in 1:W]...)
                pa += ac * Int32($(sizeof(T)))
                k += Int32(1)
            end
            $([:(@inbounds P[m0 + Int32($(4(w - 1) + d)) + sp * M] = $(accs[w])[$d].value) for w in 1:W for d in 1:4]...)
        elseif m0 < M
            # the last rows, fewer than a load: one element at a time
            $([quote
                r = m0 + Int32($(v - 1))
                if r < M
                    s = 0f0
                    k = k0
                    while k < k1
                        @inbounds s = muladd(Float32(A[ao + r + k * ac]), Float32(x[xo + k * xs]), s)
                        k += Int32(1)
                    end
                    @inbounds P[r + Int32(1) + sp * M] = s
                end
            end for v in 1:V]...)
        end
        return nothing
    end
end

"""
    gemv_launches(y, A, x, splits, partials; α, β, bias, epi) -> Vector{ArrayLaunch}

`y = epi.(α * A * x + β * y .+ bias)` for a column-major `A` (unit row stride, 16-byte
aligned columns): the split product into `partials` (M x 1 x splits, Float32), then the reduce.
"""
function gemv_launches(y, A, x, splits::Int, P; α = 1f0, β = 0f0, bias = nothing, epi = identity, wg::Int = 256)
    a = gemmstrides(A); xs = gemmstrides(x)
    M, K = size(A, 1), size(A, 2)
    a[3] == 1 || throw(ArgumentError("gemv: A must have unit row stride"))
    V = gemv_rows(eltype(A))
    nrb = cld(cld(M, V), wg)
    kchunk = cld(K, splits)
    # x as a vector: element k (0-based) at xs[1][xo + k*stride]
    xo, xstride = xs[2], (size(x, 1) == 1 ? xs[4] : xs[3])
    args = (P, a[1], xs[1], Val(wg), Int32(M), Int32(K), Int32(a[2]), Int32(a[4]), Int32(xo), Int32(xstride), Int32(kchunk), Int32(nrb))
    return [ArrayLaunch(gemv_kernel!, args, splits * nrb * wg, wg), reduce_launch(y, P; α, β, bias, epi)]
end

"""Whether `gemv_launches` can run this product: column-major A whose columns start on
16-byte boundaries."""
function gemvok(A)
    a = gemmstrides(A)
    a === nothing && return false
    V = gemv_rows(eltype(A))
    a[3] == 1 && (a[2] - 1) % V == 0 && a[4] % V == 0 && Mantle.basealignment(a[1]) >= 16
end
