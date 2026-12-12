# The narrow product distributes one packed word (four output rows) to each
# lane. Every activation column assigned to that lane uses the same four
# decoded weights. The generator keeps those accumulators in registers.
@generated function packed_gemv_partials!(P, A, B, ::Val{N}, groups::Mantle.FastDiv32,
                                         K::Int32, chunk::Int32, count::Int32, strides,
                                         ::Val{DenseA}, ::Val{DenseB}) where {N,DenseA,DenseB}
    columns = 1:N
    lanes = 1:4
    acc = [Symbol(:acc_, j, :_, r) for j in columns, r in lanes]
    weights = [Symbol(:w_, r) for r in lanes]
    input = [Symbol(:x_, j) for j in columns]
    quote
        t = (KI.get_global_id().x - 1) % Int32
        if t < count
            ao, ar, ac, bo, br, bc = strides
            split, row = griddivrem(t, groups)
            k = split * chunk
            stop = min(k + chunk, K)
            $([:($a = 0f0) for a in acc]...)
            @inbounds while k < stop
                word = A[$(DenseA ? :(row + Int32(1) + k * (groups.d % Int32)) : :(ao + row * ar + k * ac))]
                $([:($(weights[r]) = Float32(packed_int8_value(word, $(r - 1)))) for r in lanes]...)
                $([:($(input[j]) = Float32(B[$(DenseB ? :(k + Int32(1) + Int32($(j - 1)) * K) :
                                                      :(bo + k * br + Int32($(j - 1)) * bc))])) for j in columns]...)
                $([:($(acc[j,r]) = muladd($(weights[r]), $(input[j]), $(acc[j,r]))) for j in columns for r in lanes]...)
                k += Int32(1)
            end
            plane = (groups.d % Int32) * Int32(4)
            base = row * Int32(4) + split * (Int32($N) * plane)
            $([:(@inbounds P[base + Int32($(j - 1)) * plane + Int32($r)] = $(acc[j,r]))
                for j in columns for r in lanes]...)
        end
        return nothing
    end
end

packed_gemv_address(dev, dims, offset, strides, bytes) =
    plan_address_legal(Int32, dims, offset, strides, 1) &&
    plan_address_legal(Mantle.caps(dev).address_index, dims, offset, strides, bytes)

packed_gemv_strides(x) = gemmstrides(x)
function packed_gemv_strides(x::SubArray{T,N}) where {T,N}
    x isa StridedArray && N in (1, 2) || return nothing
    root, offset = strided_root(x)
    return (root, offset, stride(x, 1), N == 1 ? length(x) : stride(x, 2))
end

function packed_gemv_finish!(C, P, scales, bias, epi, ::Val{RoundFirst},
                             rows, dims, strides) where RoundFirst
    n, mp, splits = dims
    co, cr, cc, so, sr = strides
    i = (KI.get_global_id().x - 1) % Int32
    m = rows isa Int32 ? rows : rows.d % Int32
    if i < m * n
        col, row = rows isa Int32 ? (Int32(0), i) : griddivrem(i, rows)
        p = row + col * mp + Int32(1)
        @inbounds begin
            acc = P[p]
            for s in Int32(1):(splits - Int32(1))
                acc += P[p + s * mp * n]
            end
            acc *= scales[so + row * sr]
            bias === nothing || (acc += Float32(bias[row + Int32(1)]))
            c = co + row * cr + col * cc
            C[c] = eltype(C)(epi(RoundFirst ? eltype(C)(acc) : acc))
        end
    end
    return nothing
end

"""Declare the split-K product's raw accumulators. The consumer may scale and
store them or fuse the final reduction with an operation such as SwiGLU."""
function packed_gemv_partial_launch(dev, P, A::PackedInt8Weights, B)
    m, k = size(A)
    mp, n, splits = size(P)
    mg = cld(m, 4)
    mp == 4mg && size(B, 1) == k && size(B, 2) == n && 1 <= n <= 8 && splits >= 1 ||
        throw(DimensionMismatch("invalid packed GEMV partials"))
    a, b = map(packed_gemv_strides, (A.words, B))
    (a === nothing || b === nothing) && throw(UnsupportedPlan("packed GEMV requires strided operands"))
    count = Int128(mg) * splits
    I = Int32
    chunk = cld(k, splits)
    Int128(mp) * n * splits <= typemax(I) && Int128(chunk) * splits <= typemax(I) &&
        all(x -> x <= typemax(I), (a[2:4]..., b[2:4]...)) &&
        packed_gemv_address(dev, size(A.words), a[2], a[3:4], sizeof(UInt32)) &&
        packed_gemv_address(dev, (k, n), b[2], b[3:4], sizeof(eltype(B))) ||
        throw(UnsupportedPlan("packed GEMV exceeds backend index arithmetic"))
    strides = map(I, (a[2:4]..., b[2:4]...))
    group = min(256, Mantle.caps(dev).workgrouplimit)
    args = (P, a[1], b[1], Val(n), Mantle.FastDiv32(I(mg)), I(k), I(chunk), I(count), strides,
            Val(a[2:4] == (1, 1, mg)), Val(b[2:4] == (1, 1, k)))
    return KernelLaunch(packed_gemv_partials!, args, Int(count), group)
end

function packed_gemv_launches(dev, C, A::PackedInt8Weights, B, P;
                              bias = nothing, epi = identity, round_first::Bool = size(B, 2) == 1)
    m, _ = size(A)
    n = size(B, 2)
    (size(C) == (m, n) || (n == 1 && size(C) == (m,))) ||
        throw(DimensionMismatch("invalid packed GEMV destination"))
    c, s = map(packed_gemv_strides, (C, A.scales))
    (c === nothing || s === nothing) && throw(UnsupportedPlan("packed GEMV requires strided output and scales"))
    packed_gemv_address(dev, (m, n), c[2], c[3:4], sizeof(eltype(C))) &&
        packed_gemv_address(dev, (m,), s[2], (s[3],), sizeof(Float32)) &&
        all(x -> x <= typemax(Int32), (c[2:4]..., s[2:3]...)) ||
        throw(UnsupportedPlan("packed GEMV output or scales exceed backend index arithmetic"))
    work = packed_gemv_partial_launch(dev, P, A, B)
    rows = n == 1 ? Int32(m) : Mantle.FastDiv32(Int32(m))
    args = (c[1], P, s[1], bias, epi, Val(round_first), rows,
            map(Int32, (n, size(P, 1), size(P, 3))), map(Int32, (c[2:4]..., s[2:3]...)))
    return (work, KernelLaunch(packed_gemv_finish!, args, m * n, work.group))
end

# Block formats define how a slice reads its words and applies its integer dot
# products. The GEMV generator owns the lane partition, reuse and epilogue.
function block_dot_weights end
function block_dot_activation end
function block_dot_product end

@generated function block_dot_gemv!(out, decode, weights, xq, xds, bias, epi, dims,
                                    ::Val{Segments}, ::Val{N}, ::Val{R}, ::Val{L},
                                    ::Val{WG}) where {Segments,N,R,L,WG}
    quote
        rows, nb = dims
        lid = Int32(KI.get_local_id().x) - Int32(1)
        lane = lid % Int32($L)
        group = (Int32(KI.get_group_id().x) - Int32(1)) * Int32($(WG ÷ L)) + lid ÷ Int32($L)
        r0 = group * Int32($R)
        columns = nb * Int32(16)
        $(nexp(N, :c, nexp(R, :r, :(acc_c_r = 0f0))))
        for fragment in Int32(0):Int32($(cld(Segments, L) - 1))
            segment = lane % Int32($Segments) + fragment * Int32($L)
            block = lane ÷ Int32($Segments)
            while block < nb
                $(nexp(R, :r, :(weight_r = block_dot_weights(decode, weights,
                    min(r0 + Int32(r - 1), rows - Int32(1)), block, segment, nb))))
                $(nexp(N, :c, quote
                    input = block_dot_activation(decode, xq, xds, block, segment, Int32(c - 1) * columns)
                    $(nexp(R, :r, :(acc_c_r += block_dot_product(decode, weight_r, input))))
                end))
                block += Int32($(cld(L, Segments)))
            end
        end
        $(nexp(N, :c, nexp(R, :r, quote
            value = gemv_subgroup_sum(acc_c_r, Val($L))
            row = r0 + Int32(r - 1)
            if lane == Int32(0) && row < rows
                bias === nothing || (value += Float32(@inbounds bias[row + Int32(1)]))
                @inbounds out[row + Int32(1) + Int32(c - 1) * rows] = eltype(out)(epi(value))
            end
        end)))
        return nothing
    end
end

function block_dot_gemv_launch(dev, out, decode, weights, xq, xds, bias, epi, dims, segments, rows_per_group)
    rows, blocks = dims
    n = size(out, 2)
    facts = Mantle.caps(dev)
    wg = min(256, facts.workgrouplimit)
    lanes = KI.supports_shuffle(dev, Float32) ? gcd(wg, facts.subgroup, 32) : 1
    args = (out, decode, weights, xq, xds, bias, epi, (Int32(rows), Int32(blocks)),
            Val(segments), Val(n), Val(rows_per_group), Val(lanes), Val(wg))
    return KernelLaunch(block_dot_gemv!, args, cld(rows, rows_per_group * (wg ÷ lanes)) * wg, wg)
end
