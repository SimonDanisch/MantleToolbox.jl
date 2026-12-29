module ConvolutionTests
using Test, Random, Mantle
import KernelInterface as KI
import MantleBLAS as MB
using MantleBLAS: conv!
using ..TestSupport

# Convolutions as implicit GEMMs: A read through the im2col view, B the filter, C the output
# (src/convolution.jl). Checked against a direct Float64 cross-correlation.

expand(v::Integer, S) = ntuple(_ -> Int(v), S)
expand(v::Tuple, S) = v
"The low and high padding per spatial dimension, as `conv!` takes `pad`."
sides(p, S) = p isa Integer ? (expand(p, S), expand(p, S)) : length(p) == S ? (p, p) :
    (ntuple(i -> p[2i-1], S), ntuple(i -> p[2i], S))
"The output's spatial extents of a convolution of `X` by a filter of `F`."
function outsize(X, F; stride = 1, pad = 0, dilation = 1)
    S = length(X); s = expand(stride, S); d = expand(dilation, S); lo, hi = sides(pad, S)
    ntuple(i -> (X[i] + lo[i] + hi[i] - d[i] * (F[i] - 1) - 1) ÷ s[i] + 1, S)
end

"Reference cross-correlation in Float64: `x` (X..., C, N), `w` (F..., C, Cout)."
function convref(x, w, bias, O; stride = 1, pad = 0, dilation = 1)
    S = ndims(x) - 2; s = expand(stride, S); d = expand(dilation, S); lo, _ = sides(pad, S)
    C = size(x, S + 1); Cout = size(w, S + 2); images = size(x, S + 2)
    out = zeros(Float64, O..., Cout, images)
    for n in 1:images, co in 1:Cout, o in CartesianIndices(O)
        acc = bias === nothing ? 0.0 : Float64(bias[co])
        for c in 1:C, f in CartesianIndices(size(w)[1:S])
            xi = ntuple(i -> (o[i] - 1) * s[i] + (f[i] - 1) * d[i] - lo[i] + 1, S)
            all(i -> 1 <= xi[i] <= size(x, i), 1:S) || continue
            acc += Float64(x[xi..., c, n]) * Float64(w[f, c, co])
        end
        out[o, co, n] = acc
    end
    out
end

"""A convolution's operands on `d` and its Float64 reference: activation, filter, bias and
an output prefilled with -7."""
function convcase(d, X, F, C, Cout, images; stride = 1, pad = 0, dilation = 1, Tx = Float32, Tout = Float32,
                  bias = true, rng = Xoshiro(1))
    O = outsize(X, F; stride, pad, dilation)
    xh = rand(rng, Tx, X..., C, images) .- Tx(0.5); wh = rand(rng, Tx, F..., C, Cout) .- Tx(0.5)
    bh = rand(rng, Float32, Cout) .- 0.5f0
    x = Mantle.devicearray(d, xh); w = Mantle.devicearray(d, wh)
    out = Mantle.devicearray(d, fill(Tout(-7), O..., Cout, images))
    b = bias ? Mantle.devicearray(d, bh) : nothing
    (; x, w, b, out, ref = convref(xh, wh, bias ? bh : nothing, O; stride, pad, dilation))
end
"The error of `out` against `ref` (through `epi` in `T`), relative to the largest element."
relerr(out, ref, epi, ::Type{T}) where {T} =
    (r = epi === identity ? ref : Float64.(epi.(T.(ref))); maximum(abs.(Float64.(Array(out)) .- r)) / maximum(abs.(r)))

"`conv!` on `d` against the reference: the error relative to the output's largest element."
function converr(d, X, F, C, Cout, images; stride = 1, pad = 0, dilation = 1, Tx = Float32, Tout = Float32,
                 bias = true, epi = identity, rng = Xoshiro(1))
    c = convcase(d, X, F, C, Cout, images; stride, pad, dilation, Tx, Tout, bias, rng)
    conv!(c.out, c.x, c.w; stride, pad, dilation, bias = c.b, epi)
    KI.synchronize(d)
    relerr(c.out, c.ref, epi, Tout)
end

"""The errors of the derived plans `picks` (indices into the derivation's specifications) of
one convolution, each unsplit and, where it runs split, in three K ranges: `(spec, splits)
=> error`."""
function planerrs(d, X, F, C, Cout, images; picks = 1:4, stride = 1, pad = 0, dilation = 1, Tx = Float32,
                  Tout = Float32, epi = identity)
    c = convcase(d, X, F, C, Cout, images; stride, pad, dilation, Tx, Tout)
    op = MB.ConvOperation(c.out, c.x, c.w; stride, pad, dilation)
    specs = MB.plan_specs(op, Mantle.caps(d))
    errors = Pair{Tuple{MB.PlanSpec,Int},Float64}[]
    for spec in specs[filter(<=(length(specs)), collect(picks))], splits in (1, 3)
        choice = MB.prepare_execution(MB.build(spec, op), splits, d, op, c.out, c.x, c.w)
        choice === nothing && continue
        copyto!(c.out, fill(Tout(-7), size(c.out)))
        for n in 0:images-1
            MB.launch!(d, MB.conv_launches(choice, op, c.out, c.x, c.w, n; bias = c.b, epi))
        end
        KI.synchronize(d)
        push!(errors, (spec, splits) => relerr(c.out, c.ref, epi, Tout))
    end
    errors
end

function cpu()
    @testset "im2col view" begin
        # The view's offsets and predicate are the activation's elements a direct
        # cross-correlation reads, for every (m, k), in the filter's order of the reduction.
        for (X, F, s, p, d, order) in (((9, 7), (3, 3), (1, 1), (1, 1), (1, 1), (1, 2, 3)),
                                       ((11, 6), (3, 2), (2, 1), (2, 0), (1, 2), (3, 1, 2)),
                                       ((13,), (5,), (3,), (2,), (2,), (1, 2)),
                                       ((5, 6, 4), (3, 3, 3), (1, 2, 1), (1, 1, 0), (1, 1, 2), (2, 1, 3, 4)))
            S = length(X); C = 3
            view = MB.Im2col(F, s, p, d, order)
            O = map((n, f, s, p, d) -> (n + 2p - d * (f - 1) - 1) ÷ s + 1, X, F, s, p, d)
            xs = Tuple(cumprod([1, X...])[1:S+1])        # dense (X..., C)
            extents = (F..., C)
            od = map(Int32, O[1:S-1]); xsi = map(Int32, xs[1:S]); xe = map(Int32, X)
            for m in 0:prod(O)-1, k in 0:prod(F)*C-1
                x, om = MB.im2col_row(view, Int32(m), od, xsi)
                xk, ok = MB.im2col_k(view, Int32(k), Int32(C), xsi, Int32(xs[S+1]))
                o = Tuple(CartesianIndices(O)[m+1]) .- 1
                kc = Tuple(CartesianIndices(map(i -> extents[i], order))[k+1]) .- 1
                f = ntuple(i -> kc[findfirst(==(i), order)], S + 1)
                position = ntuple(i -> o[i] * s[i] + f[i] * d[i] - p[i], S)
                @test x .+ xk == position
                inside = all(i -> 0 <= position[i] < X[i], 1:S)
                @test all(i -> (x[i] + xk[i]) % UInt32 < xe[i] % UInt32, 1:S) == inside
                inside && @test om + ok == sum(position .* xs[1:S]) + f[S+1] * xs[S+1]
            end
        end
        @test_throws ArgumentError MB.Im2col((3, 3), (1, 1), (1, 1), (1, 1), (1, 1, 3))
        @test_throws ArgumentError MB.Im2col((3, 3), (0, 1), (1, 1), (1, 1), (1, 2, 3))
    end
    @testset "convolution operation" begin
        rec(T, dims) = RecordedTensor{T}(dims)
        # WHCN: A contiguous along M (the activation's W), the reduction in the filter's
        # order (kx, ky, c), B contiguous along K.
        op = MB.ConvOperation(rec(Float32, (30, 20, 64, 1)), rec(Float32, (32, 22, 3, 1)), rec(Float32, (3, 3, 3, 64)))
        @test (op.gemm.M, op.gemm.N, op.gemm.K) == (600, 64, 27)
        @test op.gemm.layouts == (:r, :k)
        @test MB.im2col_params(op.source).order == (1, 2, 3)
        # A channels-last activation and filter: the reduction runs channel first, A and B
        # are contiguous along K.
        x = PermutedDimsArray(rec(Float16, (3, 32, 22, 2)), (2, 3, 1, 4))
        w = PermutedDimsArray(rec(Float16, (3, 3, 3, 64)), (2, 3, 1, 4))
        op = MB.ConvOperation(rec(Float32, (16, 11, 64, 2)), x, w; stride = 2, pad = (1, 1, 1, 1))
        @test MB.im2col_params(op.source).order == (3, 1, 2) && op.gemm.layouts == (:k, :k)
        @test MB.im2col_params(op.source).stride == (2, 2) && op.images == 2
        # Asymmetric padding sets the output's extent; the view keeps the low side.
        op = MB.ConvOperation(rec(Float32, (16, 16, 8, 1)), rec(Float32, (32, 32, 8, 1)), rec(Float32, (3, 3, 8, 8));
                              stride = 2, pad = (0, 1, 0, 1))
        @test MB.im2col_params(op.source).padding == (0, 0)
        @test_throws DimensionMismatch MB.ConvOperation(rec(Float32, (16, 16, 8, 1)), rec(Float32, (32, 32, 8, 1)),
                                                        rec(Float32, (3, 3, 8, 8)); stride = 2, pad = 2)
        @test_throws DimensionMismatch MB.ConvOperation(rec(Float32, (30, 20, 64, 1)), rec(Float32, (32, 22, 4, 1)),
                                                        rec(Float32, (3, 3, 3, 64)))
        # A filter whose reduction modes are not one strided dimension of B.
        w = PermutedDimsArray(rec(Float32, (3, 64, 3, 3)), (1, 3, 4, 2))
        @test_throws ArgumentError MB.ConvOperation(rec(Float32, (30, 20, 64, 1)), rec(Float32, (32, 22, 3, 1)), w)
    end
end

"A dense tensor of recorded extents: the host decides on its shape and strides alone."
struct RecordedTensor{T,N} <: DenseArray{T,N}
    dims::NTuple{N,Int}
end
RecordedTensor{T}(dims::NTuple{N,Int}) where {T,N} = RecordedTensor{T,N}(dims)
Base.size(a::RecordedTensor) = a.dims
Base.getindex(::RecordedTensor, i...) = error("host selection reads no tensor data")

function cached(d)
    @testset "stored convolution choice" begin
        c = convcase(d, (24, 20), (3, 3), 16, 48, 1; pad = 1, Tx = Float16)
        op = MB.ConvOperation(c.out, c.x, c.w; pad = 1)
        fallback = MB.derivedexecution(d, op, (op, c.out, c.x, c.w))
        spec = MB.with_group(MB.plan_spec(fallback.config, op), 4)
        pick = MB.prepare_execution(MB.build(spec, op), 1, d, op, c.out, c.x, c.w)
        @test pick !== nothing && pick != fallback
        try
            MB.installchoice!(d, op, c.out, c.x, c.w, pick; bias = c.b)
            mktempdir() do dir
                path = joinpath(dir, "solutions.toml")
                MB.save_tuning(path)
                MB.clear_tuning!()
                @test MB.selectexecution(d, op, c.out, c.x, c.w; bias = c.b) == fallback
                MB.load_tuning!(path)
                @test MB.selectexecution(d, op, c.out, c.x, c.w; bias = c.b) == pick
                @test MB.selectexecution(d, op, c.out, c.x, c.w) == fallback
                conv!(c.out, c.x, c.w; pad = 1, bias = c.b)
                KI.synchronize(d)
                @test relerr(c.out, c.ref, identity, Float32) < 1e-3
                fill!(c.out, -7f0)
                graph = Mantle.Graph(d)
                MB.conv_dispatch!(graph, c.out, c.x, c.w; name = "cached conv", pad = 1, bias = c.b)
                Mantle.runonce!(graph)
                @test relerr(c.out, c.ref, identity, Float32) < 1e-3
            end
        finally
            MB.clear_tuning!()
            MB.load_tuning!()
        end
    end
end

function gpu(d)
    @testset "convolutions on $(Mantle.devicename(d))" begin
        half = MB.matrix_intrinsics(Mantle.caps(d), Float16, Float16) |> !isempty
        # 2-D in the runners' layout: padding, strides, dilations, ragged extents (edge tiles
        # and the residue of K), several images, a bias per output channel, an epilogue.
        @test converr(d, (9, 7), (3, 3), 5, 6, 1; pad = 1) < 1e-5
        @test converr(d, (33, 17), (3, 3), 7, 19, 2; pad = 1, epi = abs) < 1e-5
        @test converr(d, (31, 29), (5, 3), 4, 33, 1; stride = 2, pad = (2, 1), dilation = (1, 2)) < 1e-5
        @test converr(d, (32, 32), (3, 3), 8, 16, 1; stride = 2, pad = (0, 1, 0, 1), bias = false) < 1e-5
        @test converr(d, (64, 40), (7, 7), 3, 24, 1; stride = 4, pad = 3) < 1e-5            # SAM2's stem
        @test converr(d, (64, 64), (16, 16), 3, 32, 1; stride = 16) < 1e-5                 # a patch embedding
        @test converr(d, (24, 20), (1, 1), 48, 40, 2) < 1e-5                                 # 1x1
        # Few pixels, a deep reduction: the selection splits K.
        @test converr(d, (6, 5), (3, 3), 256, 64, 1; pad = 1) < 1e-5
        # 1-D and 3-D.
        @test converr(d, (50,), (5,), 6, 10, 3; stride = 2, pad = 2) < 1e-5
        @test converr(d, (9, 8, 7), (3, 3, 3), 5, 12, 1; pad = 1) < 1e-5
        # Half inputs, as the runners' autocast and halfconvs graphs run them.
        @test converr(d, (33, 17), (3, 3), 16, 32, 1; pad = 1, Tx = Float16, Tout = Float32) < 1e-3
        @test converr(d, (33, 17), (3, 3), 16, 32, 1; pad = 1, Tx = Float16, Tout = Float16, epi = abs) < 3e-3
        @test converr(d, (40, 24), (3, 3), 32, 48, 1; pad = 1, Tx = Float16, Tout = Float32) < 1e-3
        @test converr(d, (12, 10), (3, 3), 64, 64, 1; pad = 1, Tx = Float16, Tout = Float16) < 3e-3
        # The derivation's other plans (tiles, pipelines, operation orders, workgroup
        # orders), unsplit and split: exact tiles, and edge tiles with a residue of K.
        T = half ? Float16 : Float32
        for (X, C, Cout) in (((32, 16), 32, 64), ((30, 17), 13, 40))
            errors = planerrs(d, X, (3, 3), C, Cout, 2; picks = 1:6, pad = 1, Tx = T, epi = abs)
            @test !isempty(errors)
            @test all(e -> last(e) < (T === Float16 ? 1e-3 : 1e-5), errors)
            @test any(e -> first(e)[2] == 3, errors)
        end
    end
    cached(d)
end
end
