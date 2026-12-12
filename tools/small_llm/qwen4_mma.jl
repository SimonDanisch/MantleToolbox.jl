# Recover the input rounding in the matrix-unit product. Scaling the residual
# before conversion keeps small corrections representable in Float16.
const PROMPT_RESIDUAL_SCALE = 2048f0

@inline function split_prompt_value(value::Float32)
    hi = Float16(value)
    return hi, Float16((value - Float32(hi)) * PROMPT_RESIDUAL_SCALE)
end

function split_prompt_weights!(hi, lo, packed, grids, m::Int32, stride::Int32, format)
    tile = KI.localmemory(Float32, Val((17,32)))
    lane = Int32(KI.get_local_id().x - 1)
    row_base = Int32(KI.get_group_id().x - 1) * Int32(16)
    depth_base = Int32(KI.get_group_id().y - 1) * Int32(32)
    row = lane >> 3
    depth = (lane & Int32(7)) << 2
    values = if row_base + row < m
        packed_quad(format, packed, (row_base + row) * stride, depth_base + depth, grids...)
    else
        (0f0, 0f0, 0f0, 0f0)
    end
    for j in Int32(1):Int32(4)
        @inbounds tile[row + Int32(1), depth + j] = values[j]
    end
    KI.barrier()
    outrow = lane & Int32(15)
    padded = Int32(size(hi,1))
    for j in (lane >> 4):Int32(8):Int32(31)
        at = (depth_base + j) * padded + row_base + outrow + Int32(1)
        top, bottom = split_prompt_value(@inbounds(tile[outrow + Int32(1), j + Int32(1)]))
        @inbounds begin
            hi[at] = top
            lo[at] = bottom
        end
    end
    return nothing
end

function split_prompt_input!(hi, lo, x)
    i = Int32(KI.get_global_id().x)
    if i <= length(hi)
        top, bottom = split_prompt_value(@inbounds(x[i]))
        @inbounds begin
            hi[i] = top
            lo[i] = bottom
        end
    end
    return nothing
end

function finish_prompt_product!(out, high, left, right, m::Int32, padded::Int32)
    i = Int32(KI.get_global_id().x) - Int32(1)
    if i < length(out)
        at = (i ÷ m) * padded + i % m + Int32(1)
        @inbounds out[i + Int32(1)] =
            muladd(left[at] + right[at], inv(PROMPT_RESIDUAL_SCALE), high[at])
    end
    return nothing
end

function prompt_swiglu!(out, a, b)
    i = Int32(KI.get_global_id().x)
    i <= length(out) && (@inbounds out[i] = silu(a[i]) * b[i])
    return nothing
end

function prompt_mma_available(dev)
    caps = Mantle.caps(dev)
    return DK.coopmatkernels(caps) && caps.coopmatsubgroup == 32
end

function staged_prompt_mma!(g, out, w, x, grids, m, n; name)
    k = w.width
    padded = 16cld(m,16)
    tile(T, dims...) = Mantle.Transient.Buffer(g, T, dims)
    ah = tile(Float16,padded,k)
    al = tile(Float16,padded,k)
    bh = tile(Float16,k,n)
    bl = tile(Float16,k,n)
    high = m == padded ? out : tile(Float32,padded,n)
    left = tile(Float32,padded,n)
    right = tile(Float32,padded,n)
    Mantle.dispatch!(g, split_prompt_weights!,
        (ah, al, w.data, grids, Int32(m), Int32(w.row_stride), weight_format(w)),
        (128 * (padded ÷ 16), k ÷ 32); group=(128,1), name=name*".unpack")
    Mantle.dispatch!(g, split_prompt_input!, (bh, bl, x), 128cld(k*n,128);
                    group=128, name=name*".pack")
    blk_split = Mantle.coopmat_gemm_shape(padded,n,k; cores=max(1,Mantle.caps(g.dev).cores))
    partials = blk_split[2] == 1 ? nothing : tile(Float32,padded,n,blk_split[2])
    # Accumulate in Float32. Keep the two first-order terms of the split
    # product. The residual-by-residual term is second order in FP16 rounding.
    Mantle.coopmat_gemm_dispatch!(g, high, ah, bh, padded,n,k; blk_split, partials, name)
    Mantle.coopmat_gemm_dispatch!(g, left, al, bh, padded,n,k; blk_split, partials, name=name*".left")
    Mantle.coopmat_gemm_dispatch!(g, right, ah, bl, padded,n,k; blk_split, partials, name=name*".right")
    Mantle.dispatch!(g, finish_prompt_product!, (out, high, left, right, Int32(m), Int32(padded)),
                     128cld(m*n,128); group=128, name=name*".sum")
    return nothing
end
