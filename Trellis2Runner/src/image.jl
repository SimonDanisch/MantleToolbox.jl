"""
    cropobject(rgba) -> Array{UInt8,3}

`Trellis2ImageTo3DPipeline.preprocess_image` for an image that already has an
alpha channel: the square around every pixel with alpha above 0.8, centred on
the object, RGB premultiplied by alpha and truncated back to UInt8 as numpy's
`astype(np.uint8)` does. `rgba` is `(4, W, H)` UInt8, PIL's `(H, W, 4)` rows as
columns; the result is `(3, S, S)`.

The crop box is PIL's: integer corners from a float centre, and pixels outside
the image read as zero.
"""
function cropobject(rgba::AbstractArray{UInt8,3})
    W, H = size(rgba, 2), size(rgba, 3)
    x0, x1, y0, y1 = W, -1, H, -1
    for y in 0:(H - 1), x in 0:(W - 1)
        rgba[4, x + 1, y + 1] > 204 || continue
        x0, x1 = min(x0, x), max(x1, x)
        y0, y1 = min(y0, y), max(y1, y)
    end
    x1 >= x0 || throw(ArgumentError("the image has no pixels with alpha above 0.8"))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0)
    bx, by = cx - s ÷ 2, cy - s ÷ 2
    # PIL rounds a float box to the pixel grid.
    left, top = round(Int, bx), round(Int, by)
    right, bottom = round(Int, cx + s ÷ 2), round(Int, cy + s ÷ 2)
    out = zeros(UInt8, 3, right - left, bottom - top)
    for y in max(0, top):min(H - 1, bottom - 1), x in max(0, left):min(W - 1, right - 1)
        a = Float32(rgba[4, x + 1, y + 1]) / 255
        for c in 1:3
            v = Float32(rgba[c, x + 1, y + 1]) / 255 * a
            out[c, x - left + 1, y - top + 1] = unsafe_trunc(UInt8, v * 255)
        end
    end
    return out
end

"""
    lanczos(img, size) -> Array{UInt8,3}

PIL's `Image.resize(size, LANCZOS)` of a `(3, W, H)` UInt8 image to `(3, size,
size)`: separable Lanczos-3, its support widened by the downscale factor so it
antialiases, weights normalised per output pixel, horizontal pass first, each
pass rounded to UInt8 as PIL's 8-bit path does.
"""
function lanczos(img::AbstractArray{UInt8,3}, size_::Int)
    tmp = Array{UInt8}(undef, size(img, 1), size_, size(img, 3))
    out = Array{UInt8}(undef, size(img, 1), size_, size_)
    resamplewidth!(tmp, img)
    transpose = (1, 3, 2)
    resamplewidth!(PermutedDimsArray(out, transpose), PermutedDimsArray(tmp, transpose))
    return out
end

lanczos3(x) = x == 0 ? 1.0 : abs(x) < 3 ? 3 * sin(π * x) * sin(π * x / 3) / (π * x)^2 : 0.0

"""One PIL resampling pass along the second dimension of the supplied layout."""
function resamplewidth!(out::AbstractArray{UInt8,3}, img::AbstractArray{UInt8,3})
    insize, outsize = size(img, 2), size(out, 2)
    scale = insize / outsize
    fscale = max(scale, 1.0)
    support = 3 * fscale
    for o in 0:(outsize - 1)
        center = (o + 0.5) * scale
        lo = max(0, floor(Int, center - support + 0.5))
        hi = min(insize, floor(Int, center + support + 0.5))
        w = [lanczos3((i - center + 0.5) / fscale) for i in lo:(hi - 1)]
        w ./= sum(w)
        @inbounds for row in axes(out, 3), channel in axes(out, 1)
            acc = 0.0
            for (k, i) in enumerate(lo:(hi - 1))
                acc += w[k] * img[channel, i + 1, row]
            end
            out[channel, o + 1, row] = clamp(round(Int, acc), 0, 255)
        end
    end
    return out
end

"""
    dinoinput(rgba; size = 512) -> Array{Float32,4}

The conditioner's input: the cropped object at `size`^2, in [0, 1], normalised
with ImageNet's mean and std, as `(W, H, 3, 1)` (torch's `(1, 3, H, W)`).
"""
function dinoinput(rgba::AbstractArray{UInt8,3}; size::Int = 512)
    img = lanczos(cropobject(rgba), size)
    mean = (0.485f0, 0.456f0, 0.406f0)
    std = (0.229f0, 0.224f0, 0.225f0)
    out = Array{Float32,4}(undef, size, size, 3, 1)
    @inbounds for c in 1:3, y in 1:size, x in 1:size
        out[x, y, c, 1] = (img[c, x, y] / 255f0 - mean[c]) / std[c]
    end
    return out
end
