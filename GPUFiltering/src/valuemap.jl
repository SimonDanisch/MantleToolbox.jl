# Arrays of values shown as pixels: their range, found on the device, and grey
# pixels from them.

# One work-group: each thread folds a stride of the values, then the group folds
# the threads' results in shared memory.
function valuerange_kernel!(range, values, ::Val{N}) where {N}
    t = Int(KI.get_local_id().x)
    lo = KI.localmemory(Float32, Val((N,)))
    hi = KI.localmemory(Float32, Val((N,)))
    a, b = Inf32, -Inf32
    for i in t:N:length(values)
        @inbounds v = values[i]
        a, b = min(a, v), max(b, v)
    end
    @inbounds lo[t], hi[t] = a, b
    KI.barrier()
    s = N ÷ 2
    while s > 0
        if t <= s
            @inbounds lo[t] = min(lo[t], lo[t + s])
            @inbounds hi[t] = max(hi[t], hi[t + s])
        end
        KI.barrier()
        s ÷= 2
    end
    if t == 1
        @inbounds range[1], range[2] = lo[1], hi[1]
    end
    return nothing
end

"""
    valuerange!([device,] range, values; threads = 256) -> range

The smallest and largest of `values` in `range[1]` and `range[2]`, a `Float32`
device vector: what [`valuemap!`](@ref) reads, so that a graph shows values whose
range it never sees. One work-group of `threads` (a power of two) does it.
"""
valuerange!(range::AbstractVector{Float32}, values::AbstractArray{Float32}; threads::Integer = 256) =
    valuerange!(device(range), range, values; threads)
function valuerange!(dev, range::AbstractVector{Float32}, values::AbstractArray{Float32}; threads::Integer = 256)
    length(range) >= 2 || throw(DimensionMismatch("range holds $(length(range)) values, not 2"))
    ispow2(threads) || throw(ArgumentError("threads must be a power of two, not $threads"))
    launch!(dev, valuerange_kernel!, (range, values, Val(Int(threads))), Int(threads); groupsize = Int(threads))
    return range
end

function valuemap_kernel!(out, values, range)
    I, inside = workitem(size(out))
    inside || return nothing
    w, h = size(values, 1), size(values, 2)
    # `values` at the centre of the output pixel, bilinear, border replicated.
    x = clamp((I[1] - 0.5f0) * (Float32(w) / size(out, 1)) + 0.5f0, 1.0f0, Float32(w))
    y = clamp((I[2] - 0.5f0) * (Float32(h) / size(out, 2)) + 0.5f0, 1.0f0, Float32(h))
    xa, ya = min(unsafe_trunc(Int, x), max(w - 1, 1)), min(unsafe_trunc(Int, y), max(h - 1, 1))
    xb, yb = min(xa + 1, w), min(ya + 1, h)
    fx, fy = x - xa, y - ya
    # Linear indices: the values may carry trailing axes of one, as a network's output does.
    @inbounds a, b = values[xa + w * (ya - 1)], values[xb + w * (ya - 1)]
    @inbounds c, d = values[xa + w * (yb - 1)], values[xb + w * (yb - 1)]
    v = mixpixel(mixpixel(a, b, fx), mixpixel(c, d, fx), fy)
    @inbounds lo, hi = range[1], range[2]
    g = (v - lo) / max(hi - lo, eps(Float32))
    @inbounds out[I] = topixel(eltype(out), g, g, g, 1.0f0)
    return nothing
end

"""
    valuemap!([device,] out, values, range) -> out

`values` as grey pixels of `out`, resampled bilinearly to its size: `range[1]`
black, `range[2]` white, from a device vector such as [`valuerange!`](@ref)
writes. The first two axes of `values` are the image; any further axes must be
of length one, as a network's `(w, h, 1, 1)` output is.
"""
valuemap!(out::AbstractMatrix, values::AbstractArray{Float32}, range::AbstractVector{Float32}) =
    valuemap!(device(out), out, values, range)
function valuemap!(dev, out::AbstractMatrix{<:AnyRGB}, values::AbstractArray{Float32}, range::AbstractVector{Float32})
    length(values) == size(values, 1) * size(values, 2) ||
        throw(DimensionMismatch("values $(size(values)) is not one image"))
    launch!(dev, valuemap_kernel!, (out, values, range), size(out))
    return out
end
