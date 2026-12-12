# Convolutions as implicit GEMMs. A convolution is the GEMM C[m, n] = A[m, k] B[k, n]: m the
# output pixels of an image, n the output channels, k the reduction over the filter and the
# input channels. B is the filter as it lies in memory, C the output, and A the activation
# read through the im2col view, a layout of the activation that the copies of A read like
# any other source. The plans are the GEMM's (derive.jl), derived for that GEMM; only A's
# copy reads through the view.

# ── the im2col view ──────────────────────────────────────────────────────────

"""
    Im2col{Filter,Stride,Padding,Dilation,Order}

The activation of a convolution as the GEMM operand A[m, k], CuTe's im2col view (CUTLASS
example 59, README "im2col transform": the output's spatial strides scaled by the traversal
stride, the filter's by the dilation; the TMA im2col mode, copy_traits_sm90_im2col.hpp): a
composition of coordinate maps with the activation's memory layout, over `S` spatial
dimensions (W, H, D, fastest first):
- m runs over the output pixels of one image, column-major `(o_1, ..., o_S)`;
- k over the reduction modes in `Order`, fastest first: `i <= S` the filter's spatial
  dimension `i`, `S + 1` the input channel. IREE gathers the image in the filter's order of
  the reduction (ConvertConvToIm2ColOp.cpp 59-93, `computeInputKPerm`), so the filter is a
  plain matrix B;
- coordinate maps: input position `x_i = o_i Stride_i + f_i Dilation_i - Padding_i`,
  channel `c`;
- memory: `Σ x_i xs_i + c xsc` elements from the image's origin, the activation's run-time
  strides;
- predicate: `0 <= x_i < X_i`, the padding: CuTe's `elem_less` of an identity tensor,
  CUTLASS 2.x's `valid()` (conv2d_fprop_activation_tile_access_iterator_analytic.h 245-258).
`Padding` is the low side's; the high side only sets the output's extent.
"""
struct Im2col{Filter,Stride,Padding,Dilation,Order} end
function Im2col(filter::NTuple{S,Int}, stride::NTuple{S,Int}, padding::NTuple{S,Int}, dilation::NTuple{S,Int},
                order::NTuple{R,Int}) where {S,R}
    R == S + 1 && sort(collect(order)) == 1:S+1 || throw(ArgumentError("the reduction order must permute the filter's $S spatial modes and the channel"))
    all(>(0), (filter..., stride..., dilation...)) && all(>=(0), padding) ||
        throw(ArgumentError("filter extents, strides and dilations must be positive and paddings nonnegative"))
    Im2col{filter,stride,padding,dilation,order}()
end
im2col_params(::Im2col{F,St,P,D,O}) where {F,St,P,D,O} = (; filter = F, stride = St, padding = P, dilation = D, order = O)
spatial_rank(::Im2col{F}) where {F} = length(F)

"""The run-time entries of an im2col view a kernel binds after the GEMM's: the activation's
spatial strides `convxs_i` and channel stride `convxsc`, its spatial extents `convxe_i`,
the output's first `S - 1` extents `convod_i` and the channel count `convxcd` as divisors,
and `convxspan`, the elements of an image from its origin."""
function source_names(src::Im2col)
    S = spatial_rank(src)
    (ntuple(i -> Symbol(:convxs, i), S)..., :convxsc, ntuple(i -> Symbol(:convxe, i), S)...,
     ntuple(i -> Symbol(:convod, i), S - 1)..., :convxcd, :convxspan)
end
source_matches(::Im2col, op, shape) = op === :A

"""
    im2col_row(view, m, od, xs) -> (x, offset)

The row part of A's element `(m, k)`: output pixel `m`'s input origin `x_i = o_i Stride_i -
Padding_i` per spatial dimension and its offset `Σ x_i xs_i`, the output extents `od`
(divisors) decomposing `m`. Loop-invariant for a copy's rows: CUTLASS 2.x computes it once
per thread row (`offset_n/p/q`, the analytic iterator's constructor, 149-157), with
`FastDivmod` (the optimized iterator's `pq_divmod`/`q_divmod`).
"""
@generated function im2col_row(::Im2col{F,St,P}, m::I, od::Tuple, xs::Tuple) where {F,St,P,I}
    S = length(F)
    body = Expr[:(q0 = m)]
    for i in 1:S-1
        push!(body, :(($(Symbol(:q, i)), $(Symbol(:o, i))) = griddivrem($(Symbol(:q, i - 1)), od[$i])))
    end
    push!(body, :($(Symbol(:o, S)) = $(Symbol(:q, S - 1))))
    x = [:($(Symbol(:o, i)) * $I($(St[i])) - $I($(P[i]))) for i in 1:S]
    quote
        $(body...)
        x = $(Expr(:tuple, x...))
        (x, +($([:(x[$i] * xs[$i]) for i in 1:S]...)))
    end
end

"""
    im2col_k(view, k, cd, xs, xsc) -> (x, offset)

The reduction part of A's element `(m, k)`: `k` decomposed in the view's order (the
channel count `cd` a divisor, the filter's extents constants), the filter position's
input displacement `f_i Dilation_i` per spatial dimension and its offset with the
channel's, `Σ f_i Dilation_i xs_i + c xsc`.
"""
@generated function im2col_k(::Im2col{F,St,P,D,O}, k::I, cd, xs::Tuple, xsc) where {F,St,P,D,O,I}
    S = length(F)
    body = Expr[:(q0 = k)]
    coordinate = Vector{Symbol}(undef, S + 1)
    for (j, mode) in enumerate(O)
        coordinate[mode] = Symbol(:f, mode)
        j == S + 1 && (push!(body, :($(coordinate[mode]) = $(Symbol(:q, j - 1)))); continue)
        extent = mode <= S ? :($I($(F[mode]))) : :cd
        push!(body, :(($(Symbol(:q, j)), $(coordinate[mode])) = griddivrem($(Symbol(:q, j - 1)), $extent)))
    end
    x = [:($(coordinate[i]) * $I($(D[i]))) for i in 1:S]
    quote
        $(body...)
        x = $(Expr(:tuple, x...))
        (x, +($([:(x[$i] * xs[$i]) for i in 1:S]...), $(coordinate[S+1]) * xsc))
    end
end

"""
    im2col_load(T, base, x, om, xk, ok, xe, inside, limit::U) -> T

A's element of row part `(x, om)` and reduction part `(xk, ok)`: a `Shaders.bounded_load`
from the image's origin `base`, its predicate (`inside`, and every input position `x_i +
xk_i` inside the extents `xe`, an unsigned comparison of each) folded into the offset, as
the guarded copies fold theirs (`Residue`).
"""
@generated function im2col_load(::Type{T}, base, x::NTuple{S}, om, xk::NTuple{S}, ok, xe::NTuple{S}, inside,
                                limit::U) where {T,S,U}
    valid = foldl((a, i) -> :($a & ((x[$i] + xk[$i]) % UInt32 < xe[$i] % UInt32)), 1:S; init = :inside)
    quote
        off = om + ok
        Shaders.bounded_load(T, base, ifelse($valid, (off % $U) * $U($(sizeof(T))), $(outside(U))), limit)
    end
end

"""The im2col copy's setup once per tile: the image's origin and limit, and the row part
([`im2col_row`](@ref)) of every row the thread copies, each distinct row once; a row past
the output moves back inside it (Tensile's graShift), reaching only C's dropped rows."""
function source_setup(src::Im2col, access, t)
    t.mode === :plain || throw(UnsupportedPlan("an im2col copy gathers elements"))
    t.X === :A || throw(UnsupportedPlan("only A reads through an im2col view"))
    I = t.I; AI = t.AI; S = spatial_rank(src); p = Symbol(t.op, t.mode, t.tag, :im)
    names(stem, n) = Expr(:tuple, (Symbol(stem, i) for i in 1:n)...)
    block = quote
        $(Symbol(p, :base)) = pointer(A, $AI(ao))
        $(Symbol(p, :limit)) = unsigned_limit($AI(convxspan) * $AI($(sizeof(t.Tg))), $(t.U))
        $(Symbol(p, :od)) = $(names(:convod, S - 1))
        $(Symbol(p, :xs)) = $(names(:convxs, S))
        $(Symbol(p, :xe)) = $(names(:convxe, S))
    end
    seen = Set{Any}()
    for rep in 0:t.repetitions-1, v in 0:t.V-1
        key = copy_row_key(t, rep, v)
        key in seen && continue
        push!(seen, key)
        r = key isa Integer ? :($(t.row(0, 0)) + $I($key)) : t.row(v, rep)
        name = key_name(key)
        push!(block.args, :(($(Symbol(p, :x, name)), $(Symbol(p, :o, name))) =
            im2col_row($src, min(tm + $r, M - $I(1)), $(Symbol(p, :od)), $(Symbol(p, :xs)))))
    end
    block
end

"""The im2col copy's fetch of repetition `rep`: the reduction part ([`im2col_k`](@ref)) of
each distinct K the repetition reads, then each element an [`im2col_load`](@ref). A
residue block's elements past K read zero."""
function source_fetch!(src::Im2col, setup, t, rep)
    (; op, mode, tag, I, Tg, kk, chunk, W, access, value_delta, fetched, tile) = t
    p = Symbol(op, mode, tag, :im)
    kq = Symbol(p, :kq, rep)
    push!(setup.args, :($kq = $(kk(0, rep))))
    fetch = quote end
    kkey(v) = (vd = value_delta(v, rep); vd === nothing ? (:v, v) : vd[2])
    kname(key) = Symbol(p, :k, rep, :_, key isa Integer ? key_name(key) : Symbol(:v, key[2]))
    for v in unique(kkey(v) for v in 0:t.V-1)
        name = kname(v)
        k = v isa Integer ? :(kf + $kq + $I($v)) : :(kf + $(kk(v[2], rep)))
        push!(fetch.args, :($(Symbol(name, :kk)) = $k))
        push!(fetch.args, :(($(Symbol(name, :x)), $(Symbol(name, :o))) =
            im2col_k($src, $(Symbol(name, :kk)), convxcd, $(Symbol(p, :xs)), convxsc)))
    end
    T = stagingtype(tile)
    for w in 0:W-1
        elements = map(0:chunk-1) do j
            v = w * chunk + j
            row = key_name(copy_row_key(t, rep, v)); k = kname(kkey(v))
            inside = access isa Residue ? :($(Symbol(k, :kk)) < K) : true
            :($T(im2col_load($Tg, $(Symbol(p, :base)), $(Symbol(p, :x, row)), $(Symbol(p, :o, row)),
                $(Symbol(k, :x)), $(Symbol(k, :o)), $(Symbol(p, :xe)), $inside, $(Symbol(p, :limit)))))
        end
        push!(fetch.args, :($(fetched(rep, w * chunk)) = $(packed_chunk(elements))))
    end
    fetch
end

# ── the operation ────────────────────────────────────────────────────────────

"""
    ConvOperation(out, x, w; stride, pad, dilation)

What a convolution computes, as the GEMM its plans are derived for: `gemm`, a
[`GemmOperation`](@ref) of M output pixels per image, N output channels and K the
reduction; `source`, A's [`Im2col`](@ref) view; `input`, the activation's spatial extents;
`images`, the batch. `x` is `(X_1, ..., X_S, C, images)`, `w` `(F_1, ..., F_S, C, Cout)`,
`out` `(O_1, ..., O_S, Cout, images)`, any strides (`convstrides`).

The GEMM's input layouts follow IREE: A's contiguous dimension is the activation's
innermost one (the im2col tensor keeps its input's dimension order, Utils.cpp
`computeIm2colOutputPermutation`): M where it is spatial, K where it is the channel. The
reduction runs in the filter's order (`computeInputKPerm`), whose modes must collapse into
one strided dimension of B.
"""
struct ConvOperation
    gemm::GemmOperation
    source::Im2col
    input::Tuple
    images::Int
end
function ConvOperation(out, x, w; stride = 1, pad = 0, dilation = 1)
    S = ndims(x) - 2
    1 <= S <= 3 && ndims(w) == ndims(out) == S + 2 ||
        throw(DimensionMismatch("a convolution of 1 to 3 spatial dimensions takes x, w and out of one rank, got $(ndims(x)), $(ndims(w)), $(ndims(out))"))
    X = size(x)[1:S]; C = size(x, S + 1); images = size(x, S + 2)
    F = size(w)[1:S]; Cout = size(w, S + 2); O = size(out)[1:S]
    size(w, S + 1) == C && size(out, S + 1) == Cout && size(out, S + 2) == images ||
        throw(DimensionMismatch("x $(size(x)), w $(size(w)) and out $(size(out)) disagree on channels or images"))
    s = spatial_tuple(stride, S, "stride"); d = spatial_tuple(dilation, S, "dilation")
    low, high = padding_sides(pad, S)
    expected = map((n, f, s, d, l, h) -> (n + l + h - d * (f - 1) - 1) ÷ s + 1, X, F, s, d, low, high)
    O == expected || throw(DimensionMismatch("out's spatial extents $O are not the convolution's $expected"))
    _, _, ws = convstrides(w)
    # The filter's reduction modes by increasing stride, IREE's order of the reduction.
    order = Tuple(sortperm(collect(ws[1:S+1])))
    kstride, extents = filter_stride(ws, (F..., C), order)
    src = Im2col(F, s, low, d, order)
    xs = convstrides(x)[3]
    unit = findfirst(==(1), xs[1:S+1])
    la = unit === nothing || unit <= S ? :r : :k
    lb = contiguous(ws[S+2], kstride)
    gemm = GemmOperation(prod(O), Cout, prod(F) * C, eltype(x), eltype(w), eltype(out),
                         (la, lb === :none ? :k : lb), any(n -> guardedoutput(output_strides(out, S, n)), 0:images-1))
    ConvOperation(gemm, src, X, images)
end
Base.:(==)(a::ConvOperation, b::ConvOperation) = a.gemm == b.gemm && a.source === b.source && a.input == b.input && a.images == b.images
Base.hash(op::ConvOperation, h::UInt) = hash((op.gemm, op.source, op.input, op.images), h)

spatial_tuple(v::Integer, S, name) = ntuple(_ -> Int(v), S)
spatial_tuple(v::NTuple{S,Integer}, S2, name) where {S} =
    S == S2 ? map(Int, v) : throw(ArgumentError("$name needs $S2 entries, got $S"))
"""The low and high padding of each spatial dimension: one for all, one per dimension, or a
low and a high one per dimension (NNlib's `(w_lo, w_hi, h_lo, h_hi, ...)`)."""
padding_sides(p::Integer, S) = (ntuple(_ -> Int(p), S), ntuple(_ -> Int(p), S))
function padding_sides(p::Tuple, S)
    length(p) == S && return (map(Int, p), map(Int, p))
    length(p) == 2S && return (ntuple(i -> Int(p[2i-1]), S), ntuple(i -> Int(p[2i]), S))
    throw(ArgumentError("pad needs 1, $S or $(2S) entries, got $(length(p))"))
end
"The stride of the filter's reduction modes collapsed into one dimension of B, in `order`."
function filter_stride(ws, extents, order)
    stride = ws[order[1]]
    for j in 1:length(order)-1
        ws[order[j+1]] == ws[order[j]] * extents[order[j]] ||
            throw(ArgumentError("the filter's reduction modes do not form one strided dimension (strides $(ws[1:length(order)]))"))
    end
    stride, extents
end

"""
    convstrides(x) -> (base, offset, strides)

A convolution tensor as its storage `base`, 1-based element `offset` and strides: dense
device arrays, and those seen through `PermutedDimsArray` (a channels-last tensor indexed
`(W, H, C, N)`).
"""
convstrides(x::Union{DenseArray,Mantle.Buffer,Mantle.TransientBuffer}) = (x, 1, strides(x))
convstrides(x::Mantle.ResourceView) = (x, 1, Base.size_to_strides(1, size(x)...))
convstrides(x::PermutedDimsArray{T,N,perm}) where {T,N,perm} = (p = convstrides(parent(x)); (p[1], p[2], map(i -> p[3][i], perm)))
convstrides(x) = throw(ArgumentError("convolution tensors are dense device arrays, or permutations of them; got $(typeof(x))"))

"""Image `n`'s (from 0) output as the GEMM's C, a `gemmstrides` tuple: its pixels the rows,
which must form one strided dimension, and the channels the columns."""
function output_strides(out, S, n)
    base, offset, os = convstrides(out); O = size(out)[1:S]
    for i in 1:S-1
        os[i+1] == os[i] * O[i] || throw(ArgumentError("out's pixels must form one strided dimension (strides $os)"))
    end
    (base, offset + n * os[S+2], os[1], os[S+1])
end

"""The launch's operands of image `n` (from 0): C, A and B as `gemmstrides` tuples, the
view's run-time entries in index type `I` ([`source_names`](@ref)) and the
[`bounded_offset_type`](@ref) of its loads."""
function conv_operands(op::ConvOperation, out, x, w, n, ::Type{I}) where {I}
    S = spatial_rank(op.source); g = op.gemm
    xb, xo, xs = convstrides(x); wb, wo, ws = convstrides(w)
    kstride, _ = filter_stride(ws, (im2col_params(op.source).filter..., size(x, S + 1)), im2col_params(op.source).order)
    a = (xb, xo + n * xs[S+2], 0, 0)
    b = (wb, wo, kstride, ws[S+2])
    c = output_strides(out, S, n)
    span = image_span(x)
    source = (map(I, xs[1:S])..., I(xs[S+1]), map(I, op.input)..., map(o -> Mantle.FastDiv32(I(o)), size(out)[1:S-1])...,
              Mantle.FastDiv32(I(max(size(x, S + 1), 1))), I(span))
    offset = Int128(span) * sizeof(eltype(x)) <= typemax(UInt32) ? UInt32 : UInt64
    c, a, b, source, offset
end
"The elements of one image of `x` from its origin: the extent its bounded loads may read."
image_span(x) = (xs = convstrides(x)[3]; 1 + sum((size(x, i) - 1) * xs[i] for i in 1:ndims(x)-1))

# ── selection and launches ───────────────────────────────────────────────────

gemm_operation(op::ConvOperation) = op.gemm

"""The seeds of a convolution's opaque matrix tile: IREE's IGEMM config takes the
convolution row of its seed table (`getContractionHeuristicSeeds` with `isGemm` false,
Dialect/GPU/TargetUtils/ConfigUtils.cpp 268-289; `kDefaultSeeds.conv`, KnownTargets.cpp
1590-1595), 2 M x N tiles per subgroup small, 4 medium, 8 large and very large, where the
GEMM's row has 2, 8 and 16. Subgroups and K tiles as [`matrix_seeds`](@ref)."""
function conv_seeds(problem)
    size = gemm_size(problem...)
    MMASeeds(4, size === :small ? 2 : size === :medium ? 4 : 8, 2, 0)
end
operation_seeds(::ConvOperation) = conv_seeds
"The tuning space includes the IREE padded schedule even when an aligned one exists."
plan_specs(op::ConvOperation, facts) =
    plan_specs(op.gemm, facts; seeding = conv_seeds, include_padded = true)
"The plan of a specification for a convolution: the GEMM's, A read through the view."
build(spec::PlanSpec, op::ConvOperation) = with_a_source(Val(build(spec, op.gemm)), Val(op.source))

"""
    conv_refusal(plan, op, out, x, w, splits, facts) -> Union{Nothing,String}

Why `plan` cannot run the convolution `op`, or `nothing`: the refusals of its GEMM
([`operand_refusal`](@ref)) for every image, and an image the kernel's index type or the
backend's address arithmetic does not hold.
"""
function conv_refusal(plan::GemmPlan, op::ConvOperation, out, x, w, splits, facts)
    I = params(plan_tile(plan)).I; AI = facts.address_index; g = op.gemm
    span = image_span(x)
    all(x -> x <= typemax(I), (size(x)..., convstrides(x)[3]...)) && span <= typemax(I) ||
        return "an image of x exceeds the kernel index type $I"
    Int128(span) * sizeof(eltype(x)) <= typemax(AI) || return "an image of x exceeds backend address arithmetic"
    for n in 0:op.images-1
        c, a, b, _, _ = conv_operands(op, out, x, w, n, I)
        reason = operand_refusal(plan, c, a, b, (g.M, g.N, g.K), splits, facts, 0f0)
        reason === nothing || return reason
    end
    nothing
end

"""The prepared choice of `plan` and `splits` for a convolution, or `nothing` where the plan
refuses it: A gathers elements through its view, B's copies proved as a GEMM's."""
function prepare_execution(plan::GemmPlan, splits, dev, op::ConvOperation, out, x, w; β = 0f0)
    facts = Mantle.caps(dev)
    conv_refusal(plan, op, out, x, w, splits, facts) === nothing || return nothing
    _, _, b, _, _ = conv_operands(op, out, x, w, 0, params(plan_tile(plan)).I)
    vb, ub = plan_copy_access(plan.copy_b, b, (b[4], b[3]), (op.gemm.N, op.gemm.K), eltype(w))
    proof = prepared_plan(Val(plan), Val(false), plan_flag(vb), Val(false), plan_flag(ub), facts.address_index)
    ExecutionChoice{typeof(plan),typeof(proof)}(plan, splits, proof)
end

"""
    conv_launches(choice, op, out, x, w, n; partials = nothing, bias = nothing, epi = identity)

The launches of image `n` (from 0) of the convolution `op` by `choice`: its GEMM, the
bias per output channel (along C's columns), split as the choice says
([`product_launches`](@ref)).
"""
function conv_launches(choice::ExecutionChoice, op::ConvOperation, out, x, w, n;
                       partials = nothing, bias = nothing, epi = identity,
                       device = Mantle.Device(Mantle.KernelAbstractions.get_backend(convstrides(out)[1])))
    prepared = execution_recipe(choice); g = op.gemm
    c, a, b, source, offset_a = conv_operands(op, out, x, w, n, params(plan_tile(choice.config)).I)
    product_launches((; kw...) -> launch(prepared, c, a, b, (g.M, g.N, g.K), source; offset_a, device, kw...),
                     c, out, choice.splits, (g.M, g.N); partials, bias, biasdim = Val(2), epi)
end

"""
    conv!(out, x, w; stride = 1, pad = 0, dilation = 1, bias = nothing, epi = identity) -> out

`out = epi.(x ⋆ w .+ bias)`: the cross-correlation of the activation `x` (`X_1 x ... x X_S x C
x images`, one to three spatial dimensions) with the filter `w` (`F_1 x ... x F_S x C x
Cout`) into `out` (`O_1 x ... x O_S x Cout x images`), on `out`'s device, as an implicit GEMM:
the derived plans of its GEMM ([`derive`](@ref)), A read through the im2col view. `stride`,
`pad` and `dilation` are one number, one per spatial dimension, or for `pad` a low and a
high one per dimension (`(w_lo, w_hi, h_lo, h_hi, ...)`). `bias` holds one value per output
channel; `epi` applies to each converted output element. Inputs of half precision
accumulate in Float32.
"""
function conv!(out, x, w; stride = 1, pad = 0, dilation = 1, bias = nothing, epi = identity)
    op = ConvOperation(out, x, w; stride, pad, dilation)
    g = op.gemm
    (g.M == 0 || g.N == 0 || op.images == 0) && return out
    bias === nothing || length(bias) == g.N || throw(DimensionMismatch("bias needs $(g.N) entries, got $(length(bias))"))
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(convstrides(out)[1]))
    choice = selectexecution(dev, op, out, x, w; bias, epi)
    for n in 0:op.images-1
        launch!(dev, conv_launches(choice, op, out, x, w, n; bias, epi, device = dev))
    end
    out
end

"""
    conv_dispatch!(graph, out, x, w; name, stride = 1, pad = 0, dilation = 1, bias = nothing, epi = identity)

Declare [`conv!`](@ref) in a Mantle graph using the same implicit GEMM plans.
"""
function conv_dispatch!(graph, out, x, w; name, stride = 1, pad = 0, dilation = 1, bias = nothing, epi = identity)
    op = ConvOperation(out, x, w; stride, pad, dilation)
    g = op.gemm
    (g.M == 0 || g.N == 0 || op.images == 0) && return out
    bias === nothing || length(bias) == g.N || throw(DimensionMismatch("bias needs $(g.N) entries, got $(length(bias))"))
    choice = selectexecution(graph.dev, op, out, x, w; bias, epi)
    partials = choice.splits == 1 ? nothing : Mantle.Transient.Buffer(graph, Float32, (g.M, g.N, choice.splits))
    for n in 0:op.images-1
        image_name = op.images == 1 ? name : "$name.image$(n + 1)"
        launches = conv_launches(choice, op, out, x, w, n; partials, bias, epi, device = graph.dev)
        Mantle.dispatchlaunches!(graph, launches; name = image_name)
    end
    return out
end
