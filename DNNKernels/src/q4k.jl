"""
Q4_K weights: llama.cpp's 4.5-bit "K-quant", multiplied against int8 activations
with the GPU's packed dot product ([`Shaders.dot4x8`](@ref Shaders.dot4x8)).

Decode reads every weight once per token, so its floor is bytes over bandwidth
(`quant.jl`). Q4_K is 144 bytes per 256 weights against int8's 256: K2 Horizon 32B
reads 18.8 GB a token instead of 33.5, and decodes in 105 ms instead of 167 (8060S).

**The block is ggml's `block_q4_K`, byte for byte**, so a GGUF tensor can be used as
it is: `d` and `dmin` (fp16), twelve bytes packing eight 6-bit scales and eight
6-bit minimums, then 128 bytes of nibbles. Weight `i` of sub-block `j` (32 weights
each) is `d * scale[j] * q - dmin * min[j]`. Each 64 weights share 32 bytes of
nibbles: the low nibbles are the first 32 weights, the high nibbles the next 32. As
16-byte vectors a block is nine: the header and eight of nibbles. A row's blocks
follow each other, rows follow rows.

**Activations are quantized too**, to int8 in blocks of 32 with a float scale each
(ggml's `q8_1`), once per product. A sub-block's sum is then `dot4x8` over words
of nibbles and words of activations, scaled once; the minimum's term needs the sum
of the activation block, which the quantizer stores beside its scale.
"""

const QK_K = 256
const Q4K_VECS = 9                  # a block as 16-byte vectors
const UVec4 = NTuple{4,VecElement{UInt32}}

"""
    KQuantMatrix

A weight in one of llama.cpp's K-quant formats: [`Q4KMatrix`](@ref) or
[`Q6KMatrix`](@ref). They share the activation quantizer, the tensor-core GEMM and
the dequantizing fallback, each through its own `kq_stage`; the GEMV and the
quantizer are each format's own.
"""
abstract type KQuantMatrix end

"""
    Q4KMatrix

An `(m, k)` weight in Q4_K: `q` holds `9 * cld(k, 256)` vectors per row (see the
file's docstring). `k` is a multiple of 256.
"""
struct Q4KMatrix{Q} <: KQuantMatrix
    q::Q
    m::Int
    k::Int
end
Base.size(A::Q4KMatrix) = (A.m, A.k)
Base.size(A::Q4KMatrix, d::Integer) = d == 1 ? A.m : d == 2 ? A.k : 1
# Rank 2, but no float element type: a library GEMM must not take it for a matrix
# it can read.
Base.ndims(::Q4KMatrix) = 2
# `residentweights` passes every weight through `toback`; see `QInt8Matrix`'s.
toback(backend, A::Q4KMatrix) = Q4KMatrix(toback(backend, A.q), A.m, A.k)

# ── quantization ─────────────────────────────────────────────────────────────
#
# A port of ggml's `quantize_row_q4_K_ref`, which is what `llama-quantize` runs
# without an importance matrix. Written once for both sides: the kernel calls
# `q4k_block` per block, and so does the host reference the tests compare against.

# ggml's `nearest_int`: round half to even, in float.
@inline q4k_round(x::Float32) = unsafe_trunc(Int32, round(x))

@inline q4k_level(x::Float32, iscale::Float32, lo::Float32) =
    Float32(clamp(q4k_round(iscale * (x - lo)), Int32(0), Int32(15)))

"""
    q4k_fit(x) -> (scale, min)

One sub-block's scale and minimum: ggml's `make_qkx2_quants(32, 15, x, weights,
…, -1, 0.1, 20, false)`, a weighted least-squares search over 21 candidate
scales. The weight of a value is the sub-block's RMS plus its magnitude. As in
ggml, an accepted candidate's minimum is the origin the following candidates are
measured from.
"""
@inline function q4k_fit(x::NTuple{32,Float32})
    s2 = 0f0
    Base.Cartesian.@nexprs 32 i -> (s2 += x[i] * x[i])
    av = sqrt(s2 / 32f0)
    hi = x[1]
    lo = x[1]
    sw = av + abs(x[1])
    sx = sw * x[1]
    Base.Cartesian.@nexprs 31 j -> begin
        xi = x[j + 1]
        lo = xi < lo ? xi : lo
        hi = xi > hi ? xi : hi
        wi = av + abs(xi)
        sw += wi
        sx += wi * xi
    end
    lo = lo > 0f0 ? 0f0 : lo
    hi == lo && return (0f0, -lo)
    iscale = 15f0 / (hi - lo)
    scale = 1f0 / iscale
    best = 0f0
    Base.Cartesian.@nexprs 32 i -> begin
        diff = scale * q4k_level(x[i], iscale, lo) + lo - x[i]
        best += (av + abs(x[i])) * (diff * diff)
    end
    for is in Int32(0):Int32(20)
        iscale = (-1f0 + 0.1f0 * Float32(is) + 15f0) / (hi - lo)
        sl = 0f0
        sl2 = 0f0
        sxl = 0f0
        Base.Cartesian.@nexprs 32 i -> begin
            l = q4k_level(x[i], iscale, lo)
            wi = av + abs(x[i])
            sl += wi * l
            sl2 += wi * l * l
            sxl += wi * l * x[i]
        end
        D = sw * sl2 - sl * sl
        if D > 0f0
            ts = (sw * sxl - sx * sl) / D
            tm = (sl2 * sx - sl * sxl) / D
            if tm > 0f0
                tm = 0f0
                ts = sxl / sl2
            end
            cur = 0f0
            Base.Cartesian.@nexprs 32 i -> begin
                diff = ts * q4k_level(x[i], iscale, lo) + tm - x[i]
                cur += (av + abs(x[i])) * (diff * diff)
            end
            if cur < best
                best = cur
                scale = ts
                lo = tm
            end
        end
    end
    return (scale, -lo)
end

@inline q4k_bytes(b0, b1, b2, b3) =
    UInt32(b0) | (UInt32(b1) << 8) | (UInt32(b2) << 16) | (UInt32(b3) << 24)

@inline function q4k_nibble(x::Float32, d::Float32, dm::Float32)
    # A zero scale makes every value of the sub-block `-dm` whatever its nibble.
    # ggml leaves the search's levels there; zero dequantizes the same.
    d == 0f0 && return UInt32(0)
    return UInt32(clamp(q4k_round((x + dm) / d), Int32(0), Int32(15)))
end

"""
    q4k_block(W, row, b) -> NTuple{9,UVec4}

Block `b` (0-based) of row `row` (0-based) of the float matrix `W`.
"""
@inline function q4k_block(W, row::Int32, b::Int32)
    k0 = b * Int32(QK_K)
    # Fit and pack the same values. Reloading weights in the packing loop
    # produced corrupt nibbles on RADV even when the fitted scales matched.
    values = ntuple(Val(8)) do j
        ntuple(i -> Float32(@inbounds W[row + Int32(1), k0 + Int32((j - 1) * 32 + i)]), Val(32))
    end
    fits = map(q4k_fit, values)
    maxscale = 0f0
    maxmin = 0f0
    Base.Cartesian.@nexprs 8 j -> begin
        maxscale = fits[j][1] > maxscale ? fits[j][1] : maxscale
        maxmin = fits[j][2] > maxmin ? fits[j][2] : maxmin
    end
    iscale = maxscale > 0f0 ? 63f0 / maxscale : 0f0
    imin = maxmin > 0f0 ? 63f0 / maxmin : 0f0
    ls = ntuple(j -> min(UInt8(63), q4k_round(iscale * fits[j][1]) % UInt8), Val(8))
    lm = ntuple(j -> min(UInt8(63), q4k_round(imin * fits[j][2]) % UInt8), Val(8))
    dh = Float16(maxscale / 63f0)
    mh = Float16(maxmin / 63f0)
    # ggml's packing of eight 6-bit pairs into twelve bytes (`get_scale_min_k4`
    # reverses it): bytes 0-3 and 4-7 hold the first four scales and minimums,
    # with the top two bits of the last four above them; bytes 8-11 the low
    # four bits of the last four.
    sb(j) = ls[j] | ((ls[j + 4] >> 4) << 6)
    mb(j) = lm[j] | ((lm[j + 4] >> 4) << 6)
    lb(j) = (ls[j + 4] & 0x0f) | ((lm[j + 4] & 0x0f) << 4)
    header = (VecElement(UInt32(reinterpret(UInt16, dh)) | (UInt32(reinterpret(UInt16, mh)) << 16)),
              VecElement(q4k_bytes(sb(1), sb(2), sb(3), sb(4))),
              VecElement(q4k_bytes(mb(1), mb(2), mb(3), mb(4))),
              VecElement(q4k_bytes(lb(1), lb(2), lb(3), lb(4))))
    d = ntuple(j -> Float32(dh) * Float32(ls[j]), Val(8))
    dm = ntuple(j -> Float32(mh) * Float32(lm[j]), Val(8))
    # Vector `1 + 2g + h` holds bytes `16h:16h+15` of group `g`'s 32: the low
    # nibbles are weights `64g + 16h + i` (sub-block 2g), the high ones 32 later
    # (sub-block 2g + 1).
    nibbles = ntuple(Val(8)) do v
        g, h = (v - 1) ÷ 2, (v - 1) % 2
        ntuple(Val(4)) do w
            word = UInt32(0)
            Base.Cartesian.@nexprs 4 byte -> begin
                i = 16h + 4(w - 1) + byte
                lo = q4k_nibble(values[2g + 1][i], d[2g + 1], dm[2g + 1])
                hi = q4k_nibble(values[2g + 2][i], d[2g + 2], dm[2g + 2])
                word |= (lo | (hi << 4)) << (8 * (byte - 1))
            end
            VecElement(word)
        end
    end
    return (header, nibbles...)
end

function q4k_quantize_kernel!(Q, W, rows::Int32, nb::Int32)
    t = Int32(KI.get_global_id().x) - Int32(1)
    if t < rows * nb
        # Consecutive work-items take consecutive rows, so the column-major
        # weight is read along its contiguous axis.
        row, b = t % rows, t ÷ rows
        blk = q4k_block(W, row, b)
        base = (row * nb + b) * Int32(Q4K_VECS)
        Base.Cartesian.@nexprs 9 v -> (@inbounds Q[base + Int32(v)] = blk[v])
    end
    return nothing
end

"""
    quantizeq4k(backend, W) -> Q4KMatrix

Quantize a device-resident `(M, K)` float weight on the device. `K` must be a
multiple of 256. `W` is not modified.
"""
function quantizeq4k(backend, W::Union{AbstractMatrix,Mantle.Buffer{<:Any,2}})
    rows, K = size(W)
    K % QK_K == 0 || throw(ArgumentError("Q4_K needs a reduction extent that is a multiple of $QK_K, got $K"))
    nb = K ÷ QK_K
    dev = Mantle.todevice(backend)
    g = Mantle.Graph(dev)
    q = Mantle.Buffer(dev, UVec4, (Q4K_VECS * nb, rows))
    Mantle.dispatch!(g, q4k_quantize_kernel!, (q, W, Int32(rows), Int32(nb)), rows * nb;
                     group = 256, name = "q4kquant")
    runonce!(g)
    return Q4KMatrix(q, rows, K)
end

"""
    q4k_quantize(W::AbstractMatrix) -> Vector{UVec4}

The host reference of [`quantizeq4k`](@ref), from the same `q4k_block`.
"""
function q4k_quantize(W::AbstractMatrix)
    rows, K = size(W)
    nb = K ÷ QK_K
    Q = Vector{UVec4}(undef, Q4K_VECS * nb * rows)
    for row in 0:(rows - 1), b in 0:(nb - 1)
        blk = q4k_block(W, Int32(row), Int32(b))
        base = (row * nb + b) * Q4K_VECS
        for v in 1:Q4K_VECS
            Q[base + v] = blk[v]
        end
    end
    return Q
end

# ── dequantization ───────────────────────────────────────────────────────────

# Word `i` (0-based) of the twelve scale bytes, selected rather than indexed: a
# tuple indexed by a run-time value is spilled to memory on the device.
@inline q4k_word(hd::UVec4, i) = ifelse(i == 0, hd[2].value, ifelse(i == 1, hd[3].value, hd[4].value))
@inline q4k_byte(hd::UVec4, b) = (q4k_word(hd, b ÷ 4) >> (8 * (b % 4))) & 0xff

"""
    q4k_scalemin(hd, j) -> (scale, min)

The 6-bit scale and minimum of sub-block `j` (0-based) from a block's header
vector: ggml's `get_scale_min_k4`.
"""
@inline function q4k_scalemin(hd::UVec4, j)
    if j < 4
        return (q4k_byte(hd, j) & 0x3f, q4k_byte(hd, j + 4) & 0x3f)
    else
        return ((q4k_byte(hd, j + 4) & 0x0f) | ((q4k_byte(hd, j - 4) >> 6) << 4),
                (q4k_byte(hd, j + 4) >> 4) | ((q4k_byte(hd, j) >> 6) << 4))
    end
end

# Keep the half conversion separate from the packed header load. Otherwise
# LLVM can bitcast the entire header to eight Float16 lanes, which Vulkan
# cannot represent as a SPIR-V vector.
@noinline q4k_half(w::UInt32, i) = Float32(reinterpret(Float16, UInt16((w >> (16 * i)) & 0xffff)))

"""
    q4k_dequantize(Q::AbstractVector{UVec4}, M, K) -> Matrix{Float32}

Host dequantization, ggml's `dequantize_row_q4_K` per row.
"""
function q4k_dequantize(Q::AbstractVector{UVec4}, rows::Integer, K::Integer)
    nb = K ÷ QK_K
    W = Matrix{Float32}(undef, rows, K)
    for row in 0:(rows - 1), b in 0:(nb - 1)
        base = (row * nb + b) * Q4K_VECS
        hd = Q[base + 1]
        d, dmin = q4k_half(hd[1].value, 0), q4k_half(hd[1].value, 1)
        for j in 0:7
            sc, m = q4k_scalemin(hd, j)
            g, high = j ÷ 2, j % 2
            for i in 0:31
                byte = 32g + i
                word = Q[base + 2 + byte ÷ 16][(byte % 16) ÷ 4 + 1].value
                q = (word >> (8 * (byte % 4) + 4high)) & 0x0f
                W[row + 1, b * QK_K + 32j + i + 1] = d * Float32(sc) * Float32(q) - dmin * Float32(m)
            end
        end
    end
    return W
end

"""
    kquant_dequant!(W, Ws, kind, rows, nb)

The fp16 matrix of a K-quant weight, for products the GEMM cannot take: one
work-item per row and staging step (`kq_stage`), 32 weights. Consecutive
work-items take consecutive rows, so the column-major `W` is written along its
contiguous axis.
"""
@inline function kquant_dequant!(W, Ws, kind, rows::Int32, nb::Int32)
    t = Int32(KI.get_global_id().x) - Int32(1)
    if t < rows * nb * Int32(8)
        row, rest = t % rows, t ÷ rows
        b, v = rest ÷ Int32(8), rest % Int32(8)
        g, h = v ÷ Int32(2), v % Int32(2)
        x = kq_stage(kind, Ws, row, b, g, h, nb)
        k0 = b * Int32(QK_K) + Int32(64) * g + Int32(16) * h      # 0-based column of the first sixteen
        Base.Cartesian.@nexprs 4 w -> Base.Cartesian.@nexprs 4 e -> begin
            i = k0 + Int32(4 * (w - 1) + e - 1)
            @inbounds W[row + Int32(1) + i * rows] = eltype(W)(x[w][e].value)
            @inbounds W[row + Int32(1) + (i + Int32(32)) * rows] = eltype(W)(x[w + 4][e].value)
        end
    end
    return nothing
end

q4k_dequant_kernel!(W, Q, rows::Int32, nb::Int32) = kquant_dequant!(W, (Q,), Val(:q4k), rows, nb)

# ── activations ──────────────────────────────────────────────────────────────

"""
    q8act_kernel!(xq, xds, B, K, n)

Each 32 values of each column of `B` (`K x N`) as int8 with one scale: ggml's
`quantize_row_q8_1`, with the sum of the block kept as `d * sum` and both in
fp32. `xq` holds a column as `K ÷ 16` vectors of four words, `xds` the `(d, d *
sum)` pairs, `K ÷ 32` per column. One work-item per block.
"""
function q8act_kernel!(xq, xds, B, K::Int32, n::Int32)
    t = Int32(KI.get_global_id().x) - Int32(1)
    if t < n
        nk = K ÷ Int32(32)
        blk, col = t % nk, t ÷ nk
        k0 = blk * Int32(32) + col * K
        amax = 0f0
        Base.Cartesian.@nexprs 32 i -> begin
            x_i = Float32(@inbounds B[k0 + Int32(i)])
            amax = max(amax, abs(x_i))
        end
        d = amax / 127f0
        id = d == 0f0 ? 0f0 : 1f0 / d
        Base.Cartesian.@nexprs 32 i -> (q_i = q4k_round(x_i * id))
        s = Int32(0)
        Base.Cartesian.@nexprs 32 i -> (s += q_i)
        word(a, b, c, e) = q4k_bytes(a % UInt8, b % UInt8, c % UInt8, e % UInt8)
        base = (blk + col * nk) * Int32(2)
        @inbounds begin
            xq[base + Int32(1)] = (VecElement(word(q_1, q_2, q_3, q_4)), VecElement(word(q_5, q_6, q_7, q_8)),
                                   VecElement(word(q_9, q_10, q_11, q_12)), VecElement(word(q_13, q_14, q_15, q_16)))
            xq[base + Int32(2)] = (VecElement(word(q_17, q_18, q_19, q_20)), VecElement(word(q_21, q_22, q_23, q_24)),
                                   VecElement(word(q_25, q_26, q_27, q_28)), VecElement(word(q_29, q_30, q_31, q_32)))
            xds[base + Int32(1)] = d
            xds[base + Int32(2)] = d * Float32(s)
        end
    end
    return nothing
end

# ── the product ──────────────────────────────────────────────────────────────
#
# A group of up to 32 lanes per `R` rows, its lanes along the reduction. With
# 32 lanes a group reads four consecutive blocks of a row (576 contiguous bytes)
# per step. Lane `p` of a block's eight takes nibble vector `p`: half `h`
# of group `j`, sixteen weights of sub-block `2j` and the sixteen of `2j + 1`.
# Its activations are two vectors per column, read once per step and used for
# all `R` rows; that reuse is what `R` is for.
#
# The minimum's term belongs to a whole sub-block, so of the two lanes sharing
# one only `h == 0` adds it. Columns are `N` up to eight: a token, or a token and
# drafts checked in the same pass, which read every weight once for all of them.

@inline q4k_lo(w::UInt32) = w & 0x0f0f0f0f
@inline q4k_hi(w::UInt32) = (w >> 4) & 0x0f0f0f0f

@inline q4k_dot(q::UVec4, x::UVec4, f) =
    Shaders.dot4x8(f(q[1].value), x[1].value) + Shaders.dot4x8(f(q[2].value), x[2].value) +
    Shaders.dot4x8(f(q[3].value), x[3].value) + Shaders.dot4x8(f(q[4].value), x[4].value)

q4krows(n) = n >= 4 ? 2 : 1

"""
The widest product that runs as GEMV passes of eight columns, each a read of the
weight, where the K-quant GEMM could run instead. Measured on the
8060S at Horizon's qkv and down projections, in ms:

    columns            16     32     64    128    512
    qkv   GEMV passes  0.25   0.46   0.92   1.83   7.30
          GEMM         0.33   0.36   0.49   0.71   2.79
    down  GEMV passes  0.84   1.66   3.30   6.58  26.34
          GEMM         1.39   1.13   1.45   1.96   9.54
"""
const Q4K_GEMV_COLUMNS = Ref(16)

"""Where the GEMM has no tile, GEMV passes up to this many columns and the fp16
GEMM on a dequantized copy of the weight past it."""
const Q4K_GEMV_FALLBACK = 128

struct KQuantDot{Kind} end
kqdot(::Q4KMatrix) = KQuantDot{:q4k}(), 8

@inline function MantleBLAS.block_dot_weights(::KQuantDot{:q4k}, weights, row, block, segment, nb)
    Q = first(weights)
    j, h = divrem(segment, Int32(2))
    base = (row * nb + block) * Int32(Q4K_VECS)
    hd = @inbounds Q[base + Int32(1)]
    q = @inbounds Q[base + Int32(2) + segment]
    d, dmin = q4k_half(hd[1].value, 0), q4k_half(hd[1].value, 1)
    sl, ml = q4k_scalemin(hd, Int32(2) * j)
    sh, mh = q4k_scalemin(hd, Int32(2) * j + Int32(1))
    return (q, d, dmin, sl, ml, sh, mh, h == Int32(0))
end

@inline function MantleBLAS.block_dot_activation(::KQuantDot{:q4k}, xq, xds, block, segment, offset)
    j, h = divrem(segment, Int32(2))
    xv = block * Int32(16) + Int32(4) * j + h + offset
    xs = (block * Int32(8) + Int32(2) * j) * Int32(2) + offset
    @inbounds return (xq[xv + Int32(1)], xq[xv + Int32(3)], xds[xs + Int32(1)],
                      xds[xs + Int32(2)], xds[xs + Int32(3)], xds[xs + Int32(4)])
end

@inline function MantleBLAS.block_dot_product(::KQuantDot{:q4k}, weight, input)
    q, d, dmin, sl, ml, sh, mh, keepmin = weight
    xlo, xhi, dlo, slo, dhi, shi = input
    il = q4k_dot(q, xlo, q4k_lo)
    ih = q4k_dot(q, xhi, q4k_hi)
    return d * (Float32(sl) * dlo * Float32(il) + Float32(sh) * dhi * Float32(ih)) -
           Float32(keepmin) * dmin * (Float32(ml) * slo + Float32(mh) * shi)
end

function kqgemv_launch(dev, out, A::KQuantMatrix, xq, xds, bias, epi, R)
    m, k = size(A)
    decode, segments = kqdot(A)
    return MantleBLAS.block_dot_gemv_launch(dev, out, decode, kqarrays(A), xq, xds, bias, epi,
                                          (m, k ÷ QK_K), segments, R)
end

"""
    kqgemv!(backend, out, A::KQuantMatrix, B; bias, epilogue, R) -> out

`out = epilogue.(A * B .+ bias)` for a `B` of one to eight columns: the
activations quantized to int8, then one pass over the weight for all columns. `R`
is the rows a group takes; two from four columns on, where reusing the
activations across rows was measured faster on the 8060S.
"""
function kqgemv!(backend, out, A::KQuantMatrix, B; bias = nothing, epilogue = identity,
                  R::Int = q4krows(size(B, 2)))
    m, k = size(A)
    n = size(B, 2)
    size(B, 1) == k && size(out) == (m, n) || throw(DimensionMismatch("kqgemv! operands"))
    1 <= n <= 8 || throw(ArgumentError("kqgemv! takes one to eight columns, got $n"))
    dev = Mantle.todevice(backend)
    g = Mantle.Graph(dev)
    xq = Mantle.Buffer(dev, UVec4, (k ÷ 16, n))
    xds = Mantle.Buffer(dev, Float32, (k ÷ 16, n))
    Mantle.dispatch!(g, q8act_kernel!, (xq, xds, B, Int32(k), Int32(n * (k ÷ 32))), n * (k ÷ 32);
                     group = 256, name = "q8act")
    l = kqgemv_launch(dev, out, A, xq, xds, bias, epilogue, R)
    Mantle.dispatch!(g, l.kern, l.args, l.ndrange; group = l.group, name = "q4kgemv")
    runonce!(g)
    return out
end

# K-quant copy atom. A lane stages sixteen values from each of the two
# subblocks packed in the same 16-byte vector.
const KQUANT_COPY_KEYS = (16, 64)

@inline q4k_h4(a, b, c, d) = (VecElement(Float16(a)), VecElement(Float16(b)),
                              VecElement(Float16(c)), VecElement(Float16(d)))
# The four weights of byte lane `f` (low or high nibbles) of word `w`.
@inline q4k_word4(w::UInt32, f, s::Float32, o::Float32) =
    q4k_h4(s * Float32(f(w) & 0x0f) - o, s * Float32((f(w) >> 8) & 0x0f) - o,
           s * Float32((f(w) >> 16) & 0x0f) - o, s * Float32((f(w) >> 24) & 0x0f) - o)

"""
    kq_stage(Val(kind), Ws, row, b, g, h, nb) -> NTuple{8,NTuple{4,VecElement{Float16}}}

The staging step of a K-quant format: weights `16h + i` and `32 + 16h + i` (`i`
0 to 15) of the `g`-th 64 (`g` 0 to 3) of block `b` of row `row`, dequantized,
four to a vector, the first sixteen then the second. All 0-based; `Ws` are the
format's arrays, `nb` the blocks in a row.
"""
function kq_stage end

# A Q4_K group is one vector of nibbles per half: low nibbles the first 32
# weights, high the next.
@inline function kq_stage(::Val{:q4k}, Ws, row::Int32, b::Int32, g::Int32, h::Int32, nb::Int32)
    Q = Ws[1]
    vb = (row * nb + b) * Int32(Q4K_VECS)
    hd = @inbounds Q[vb + Int32(1)]
    qv = @inbounds Q[vb + Int32(2) + Int32(2) * g + h]
    d, dmin = q4k_half(hd[1].value, 0), q4k_half(hd[1].value, 1)
    sl, ml = q4k_scalemin(hd, Int32(2) * g)
    sh, mh = q4k_scalemin(hd, Int32(2) * g + Int32(1))
    dl, ol = d * Float32(sl), dmin * Float32(ml)
    dh, oh = d * Float32(sh), dmin * Float32(mh)
    lo = ntuple(w -> q4k_word4(qv[w].value, identity, dl, ol), Val(4))
    hi = ntuple(w -> q4k_word4(qv[w].value, x -> x >> 4, dh, oh), Val(4))
    return (lo..., hi...)
end

# The same weights as `kq_stage`, staged for the GEMM's matrix units. `kq_stage`
# narrows `s * q - o`, a float product, with `Float16`, which Lava's
# exact-narrowing pass spells in ~20 integer operations a weight so that a
# driver cannot fuse the product into the conversion (RADV would: one rounding
# of the exact value instead of Julia's two). For an operand staged for the
# matrix units either rounding is right, and `stagehalf` lets the conversion be
# the hardware's: the select it narrows is not arithmetic the pass looks
# through. It differs from `Float16` only for NaN, which no weight is. GPU time
# at 512 columns: Q4_K 15-19% less (8192x2048: 1.07 -> 0.87 ms), Q6_K 8-16%.
# Computing the weights in Float16 from exact halves was a little faster still,
# but 4-10x less accurate: a Q4_K weight is a scale and a minimum that cancel.
function kq_stage_mma end

@inline stagehalf(x::Float32) = Float16(ifelse(x == x, x, 0f0))
@inline q4k_h4_mma(a, b, c, d) = (VecElement(stagehalf(a)), VecElement(stagehalf(b)),
                                  VecElement(stagehalf(c)), VecElement(stagehalf(d)))
@inline q4k_word4_mma(w::UInt32, f, s::Float32, o::Float32) =
    q4k_h4_mma(s * Float32(f(w) & 0x0f) - o, s * Float32((f(w) >> 8) & 0x0f) - o,
               s * Float32((f(w) >> 16) & 0x0f) - o, s * Float32((f(w) >> 24) & 0x0f) - o)

@inline function kq_stage_mma(::Val{:q4k}, Ws, row::Int32, b::Int32, g::Int32, h::Int32, nb::Int32)
    Q = Ws[1]
    vb = (row * nb + b) * Int32(Q4K_VECS)
    hd = @inbounds Q[vb + Int32(1)]
    qv = @inbounds Q[vb + Int32(2) + Int32(2) * g + h]
    d, dmin = q4k_half(hd[1].value, 0), q4k_half(hd[1].value, 1)
    sl, ml = q4k_scalemin(hd, Int32(2) * g)
    sh, mh = q4k_scalemin(hd, Int32(2) * g + Int32(1))
    dl, ol = d * Float32(sl), dmin * Float32(ml)
    dh, oh = d * Float32(sh), dmin * Float32(mh)
    lo = ntuple(w -> q4k_word4_mma(qv[w].value, identity, dl, ol), Val(4))
    hi = ntuple(w -> q4k_word4_mma(qv[w].value, x -> x >> 4, dh, oh), Val(4))
    return (lo..., hi...)
end

struct KQuantCopy{Kind} end

@inline function (::KQuantCopy{Kind})(weights, row, key, k) where {Kind}
    # The copy passes a nonnegative K position, so the packed format's
    # power-of-two block and group offsets are bit fields.
    block_shift = trailing_zeros(QK_K)
    run, span = KQUANT_COPY_KEYS
    group = (key >>> trailing_zeros(span)) & Int32(QK_K ÷ span - 1)
    half = (key >>> trailing_zeros(run)) & Int32(1)
    return kq_stage_mma(Val(Kind), weights, row, key >>> block_shift, group, half, k >>> block_shift)
end

packed_kquant(A::Q4KMatrix) = MantleBLAS.BlockPackedWeights(kqarrays(A), KQuantCopy{:q4k}(), size(A), KQUANT_COPY_KEYS, :q4k)

kqarrays(A::Q4KMatrix) = (A.q,)
kqdequant_kernel(::Q4KMatrix) = q4k_dequant_kernel!

# The activation-preparation pass asks whether this consumer can use a matrix
# schedule before it commits to quantizing the activation for GEMV.
function kquant_matrix_possible(caps, ::Type{T}, m, k, n) where {T}
    T in (Float16, Float32) && k % QK_K == 0 && min(m, k, n) > 0 || return false
    op = MantleBLAS.GemmOperation(m, n, k, Float16, Float16, T, (:k, :k), false)
    facts = Mantle.DeviceCaps(caps; mapped_matrix = false)
    for alternatives in (false, true)
        plans = MantleBLAS.block_packed_specs(op, facts, KQUANT_COPY_KEYS; alternatives, matrix_only = true)
        any(p -> MantleBLAS.block_packed_ownership(p.tile, KQUANT_COPY_KEYS) !== nothing, plans) && return true
    end
    return false
end
