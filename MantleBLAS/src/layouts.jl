# Layouts describe zero-based logical coordinates and ELEMENT offsets. Only
# transfer alignment uses bytes. These descriptors are immutable/isbits and do
# not own memory or expose opaque cooperative-matrix component order.

struct RuntimeStride{Slot} end
RuntimeStride(slot::Integer) = slot > 0 ? RuntimeStride{Int(slot)}() :
    throw(ArgumentError("runtime stride slots are one-based"))

shape_size(s::Integer) = s
shape_size(s::Tuple) = prod(map(shape_size, s))
shape_valid(s::Integer) = s > 0
shape_valid(s::Tuple) = !isempty(s) && all(shape_valid, s)
congruent(s::Integer, d::Union{Integer,RuntimeStride}) = true
congruent(s::Tuple, d::Tuple) = length(s) == length(d) && all(map(congruent, s, d))
congruent(s, d) = false
stride_valid(d::Integer) = d >= 0
stride_valid(::RuntimeStride{S}) where S = S isa Integer && S > 0
stride_valid(d::Tuple) = all(stride_valid, d)

"""Static nested shape/stride map. Runtime strides are explicit `RuntimeStride{slot}()` leaves.
`Layout(shape)` is the compact column-major layout of `shape` (CuTe `make_layout(shape)`)."""
struct Layout{Shape,Stride} end
function Layout(shape, stride)
    shape_valid(shape) || throw(ArgumentError("layout dimensions must be positive"))
    congruent(shape, stride) || throw(ArgumentError("shape and stride must have identical structure"))
    stride_valid(stride) || throw(ArgumentError("strides must be nonnegative or runtime stride slots"))
    Layout{shape,stride}()
end
Layout(shape) = Layout(shape, first(compact_strides(shape, 1)))
layout_shape(::Layout{S}) where S = S
layout_stride(::Layout{S,D}) where {S,D} = D
layout_size(l::Layout) = shape_size(layout_shape(l))
layout_rank(l::Layout) = shape_rank(layout_shape(l))
shape_rank(s::Tuple) = length(s)
shape_rank(s) = 1

# Column-major strides of `s` from `start`, and the stride past its last element.
compact_strides(s::Integer, start) = (start, start * s)
function compact_strides(s::Tuple, start)
    strides = ()
    for x in s
        d, start = compact_strides(x, start)
        strides = (strides..., d)
    end
    strides, start
end

@inline resolve_stride(d::Integer, runtime::Tuple) = d
@inline resolve_stride(::RuntimeStride{S}, runtime::Tuple) where S = runtime[S]
@inline layout_offset(c::Integer, s::Integer, d::Integer, runtime) = c * oftype(c,d)
@inline layout_offset(c::Integer, s::Integer, d::RuntimeStride, runtime) = c * resolve_stride(d,runtime)
# Mode by mode, summed left to right, without a closure: the CUDA and ROCm kernel compilers
# do not force inlining, and Julia left a mapped closure as a call that took the shape and
# strides from memory and hid the offsets' alignment (split 16-byte shared stores on CUDA).
@inline layout_offset(c::Tuple, s::Tuple, d::Tuple, runtime) =
    mode_offsets(layout_offset(first(c),first(s),first(d),runtime),Base.tail(c),Base.tail(s),Base.tail(d),runtime)
@inline mode_offsets(offset, ::Tuple{}, ::Tuple{}, ::Tuple{}, runtime) = offset
@inline mode_offsets(offset, c::Tuple, s::Tuple, d::Tuple, runtime) =
    mode_offsets(offset+layout_offset(first(c),first(s),first(d),runtime),Base.tail(c),Base.tail(s),Base.tail(d),runtime)
@inline function layout_offset(c::Integer, s::Tuple, d::Tuple, runtime)
    headsize = oftype(c,shape_size(first(s)))
    x = layout_offset(rem(c, headsize), first(s), first(d), runtime)
    length(s) == 1 && return x
    x + layout_offset(div(c, headsize), Base.tail(s), Base.tail(d), runtime)
end
@inline (l::Layout{S,D})(coord, runtime::Tuple=()) where {S,D} = layout_offset(coord,S,D,runtime)

@inline shape_coords(s::Integer, i::Integer) = i
@inline function shape_coords(s::Tuple, i::Integer)
    n = oftype(i,shape_size(first(s)))
    h = shape_coords(first(s), rem(i,n))
    length(s) == 1 && return (h,)
    (h, shape_coords(Base.tail(s),div(i,n))...)
end
layout_coords(l::Layout, i::Integer) = shape_coords(layout_shape(l),i)
"CuTe `elem_less`: whether every mode of coordinate `c` lies below that mode of `s`."
@inline elem_less(c::Tuple, s::Tuple) = reduce(&, map(<, c, s))
coord_inbounds(s::Integer,c::Integer) = 0 <= c < s
coord_inbounds(s::Tuple,c::Tuple) = length(s) == length(c) && all(map(coord_inbounds,s,c))
coord_inbounds(s::Tuple,c::Integer) = 0 <= c < shape_size(s)
layout_inbounds(l::Layout,c) = coord_inbounds(layout_shape(l),c)

function shape_span(s::Integer,d,runtime)
    stride = resolve_stride(d,runtime)
    stride >= 0 || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    (s-1)*stride
end
shape_span(s::Tuple,d::Tuple,runtime) = sum(map((x,y)->shape_span(x,y,runtime),s,d))
layout_span(::Layout{S,D}, runtime::Tuple=()) where {S,D} = 1+shape_span(S,D,runtime)
"CuTe `cosize`: one past the largest offset of a static layout."
layout_cosize(l::Layout) = layout_span(l)

"""Insert `pad` ELEMENTS after every `block` ELEMENTS of a flat offset."""
struct BlockPad{Block,Pad} end
function BlockPad(block::Integer,pad::Integer)
    block > 0 && pad >= 0 || throw(ArgumentError("block must be positive and padding nonnegative"))
    BlockPad{Int(block),Int(pad)}()
end
@inline (::BlockPad{B,P})(offset::Integer, runtime::Tuple=()) where {B,P} = offset + div(offset,oftype(offset,B))*oftype(offset,P)

"""CuTe `Swizzle{B,M,S}`: XOR the `B` bits of an offset that start at bit `M+S` into
the `B` bits that start at bit `M` (`S < 0` the other way). A bijection on the integers;
`M` least significant bits, the units it permutes, stay in place."""
struct Swizzle{B,M,S} end
function Swizzle(b::Integer, m::Integer, s::Integer)
    b >= 0 && m >= 0 && abs(s) >= b || throw(ArgumentError("a swizzle needs B, M >= 0 and |S| >= B"))
    Swizzle{Int(b),Int(m),Int(s)}()
end
swizzle_masks(::Swizzle{B,M,S}) where {B,M,S} = (((1<<B)-1) << (M+max(0,S)), ((1<<B)-1) << (M-min(0,S)))
# The unit's offset is swizzled apart from the position in the unit, which the swizzle
# keeps: the compiler then sees consecutive elements of a unit at consecutive offsets
# (a mapped matrix load merges them into one vector load).
@inline function (sw::Swizzle{B,M,S})(offset::Integer, runtime::Tuple=()) where {B,M,S}
    y = oftype(offset, first(swizzle_masks(sw)))
    low = offset & oftype(offset, (1 << M) - 1)
    unit = offset - low
    (S >= 0 ? xor(unit, (unit & y) >> S) : xor(unit, (unit & y) << -S)) + low
end

struct ComposedLayout{Outer,Inner}
    outer::Outer
    inner::Inner
end
compose_layout(outer,inner) = ComposedLayout(outer,inner)
@inline (l::ComposedLayout)(coord,runtime::Tuple=()) = l.outer(l.inner(coord,runtime),runtime)
layout_shape(l::ComposedLayout) = layout_shape(l.inner)
layout_size(l::ComposedLayout) = layout_size(l.inner)
layout_rank(l::ComposedLayout) = layout_rank(l.inner)
layout_coords(l::ComposedLayout,i::Integer) = layout_coords(l.inner,i)
layout_inbounds(l::ComposedLayout,c) = layout_inbounds(l.inner,c)
function layout_span(l::ComposedLayout,runtime::Tuple=())
    all(s->s>=0,runtime) || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    maximum(l(i,runtime) for i in 0:layout_size(l)-1)+1
end
layout_span(l::ComposedLayout{<:BlockPad},runtime::Tuple=()) = l.outer(layout_span(l.inner,runtime)-1)+1
layout_cosize(l::ComposedLayout) = layout_span(l)
"""The elements a shared tile allocates: its cosize, a padded tile's padding after its last
block included, a swizzled tile's power-of-two cosize (the swizzle permutes within it)."""
storage_extent(l::Layout) = layout_cosize(l)
storage_extent(l::ComposedLayout{<:BlockPad}) = l.outer(storage_extent(l.inner))
function storage_extent(l::ComposedLayout{Swizzle{B,M,S}}) where {B,M,S}
    n = storage_extent(l.inner)
    ispow2(n) && M + abs(S) + B <= trailing_zeros(n) || throw(ArgumentError("a swizzle must permute within its tile"))
    n
end

static_stride(::Integer)=true
static_stride(::RuntimeStride)=false
static_stride(d::Tuple)=all(static_stride,d)
blockpad_remainder_span(s::Integer,d::Integer,b)=big(s-1)*rem(d,b)
blockpad_remainder_span(s::Tuple,d::Tuple,b)=sum(map((x,y)->blockpad_remainder_span(x,y,b),s,d))
blockpad_affine_stride(d::Integer,b,p)=big(d)+big(p)*div(d,b)
blockpad_affine_stride(d::Tuple,b,p)=map(x->blockpad_affine_stride(x,b,p),d)
machine_stride(d::Integer)=d<=typemax(Int)
machine_stride(d::Tuple)=all(machine_stride,d)
int_stride(d::Integer)=Int(d)
int_stride(d::Tuple)=map(int_stride,d)

# Split every mode that steps within a block of `b` elements but runs past it into its
# in-block part and the rest, which steps by whole blocks: CuTe's composition of the
# block layout (b, n÷b):(1, b) with the mode, where it divides.
block_refinement(s::Integer,d::Integer,b)=
    0<d<b && b%d==0 && b÷d<s && s%(b÷d)==0 ? ((b÷d,s÷(b÷d)),(d,b)) : (s,d)
function block_refinement(s::Tuple,d::Tuple,b)
    r=map((x,y)->block_refinement(x,y,b),s,d)
    map(first,r),map(last,r)
end

"""Simplify a layout while preserving offsets within its declared coordinate domain.

For `BlockPad ∘ Layout`, the modes are first split at padding block boundaries; an
affine result exists when the sum of all bounded stride remainders then cannot carry
into another padding block. The proof uses the static nested shape, not assumptions
about a GPU's lanes or matrix fragments. Runtime strides and domains that may carry
retain the original composition. This is a construction-time transformation; it
performs no per-access checks.
"""
simplify_layout(l)=l
function simplify_layout(l::ComposedLayout{BlockPad{B,P},Layout{S0,D0}}) where {B,P,S0,D0}
    P==0 && return l.inner
    static_stride(D0) || return l
    S,D=block_refinement(S0,D0,B)
    blockpad_remainder_span(S,D,B)<B || return l
    strides=blockpad_affine_stride(D,B,P)
    machine_stride(strides) || return l
    Layout(S,int_stride(strides))
end

"Composition of independent logical coordinate maps with a physical memory map."
struct CoordinateLayout{Memory,Maps}
    memory::Memory
    maps::Maps
end
@inline (l::CoordinateLayout)(coord,runtime::Tuple=()) =
    l.memory(map(m->m(coord,runtime),l.maps),runtime)
layout_shape(l::CoordinateLayout)=layout_shape(first(l.maps))
layout_size(l::CoordinateLayout)=shape_size(layout_shape(l))
layout_coords(l::CoordinateLayout,i::Integer)=shape_coords(layout_shape(l),i)
layout_inbounds(l::CoordinateLayout,c)=coord_inbounds(layout_shape(l),c)
function layout_span(l::CoordinateLayout,runtime::Tuple=())
    all(s->s>=0,runtime) || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    maximum(l(i,runtime) for i in 0:layout_size(l)-1)+1
end

function weighted_strides(strides::Tuple,weights::Tuple)
    first(strides) isa Integer && return sum(map((d,w)->big(d)*w,strides,weights))
    ntuple(i->weighted_strides(map(d->d[i],strides),weights),length(first(strides)))
end

"""Compose scalar coordinate maps into a physical layout over their common domain.

All coordinate maps accept the same input coordinates. Their scalar outputs
are the top-level logical coordinates of `memory`. Static affine memory axes
and coordinate maps combine into one stride tree; blocked padding is then
simplified when its domain proves there are no remainder carries. Other cases
retain a callable composition with identical semantics. Runtime stride slots
refer to the same runtime tuple in both memory and coordinate maps.
"""
function compose_coordinate_layout(memory,maps::Tuple)
    isempty(maps) && throw(ArgumentError("coordinate composition requires at least one map"))
    shape=layout_shape(first(maps))
    all(m->layout_shape(m)==shape,maps) || throw(ArgumentError("coordinate maps must share an input domain"))
    memoryshape=layout_shape(memory)
    memoryshape isa Tuple && length(memoryshape)==length(maps) ||
        throw(ArgumentError("coordinate map count must match physical layout modes"))
    compose_coordinates(memory,maps)
end
compose_coordinates(memory,maps)=CoordinateLayout(memory,maps)
function compose_coordinates(memory::Layout{S,D},maps) where {S,D}
    all(x->x isa Integer,D) && all(m->m isa Layout && static_stride(layout_stride(m)),maps) ||
        return CoordinateLayout(memory,maps)
    strides=weighted_strides(map(layout_stride,maps),D)
    machine_stride(strides) || return CoordinateLayout(memory,maps)
    Layout(layout_shape(first(maps)),int_stride(strides))
end
function compose_coordinates(memory::ComposedLayout,maps)
    simplify_layout(compose_layout(memory.outer,compose_coordinate_layout(memory.inner,maps)))
end

"""Permute the top-level coordinate modes; does not rearrange stored values."""
function permute_layout(::Layout{S,D},order::Tuple) where {S,D}
    S isa Tuple && sort(collect(order)) == collect(1:length(S)) ||
        throw(ArgumentError("order must permute all top-level modes"))
    Layout(map(i->S[i],order),map(i->D[i],order))
end
"""Split one static affine mode into nested factors, first factor fastest."""
function split_layout(::Layout{S,D},mode::Integer,factors::Tuple) where {S,D}
    S isa Tuple && 1 <= mode <= length(S) || throw(ArgumentError("invalid split mode"))
    S[mode] isa Integer && D[mode] isa Integer || throw(ArgumentError("split requires a static scalar mode"))
    shape_valid(factors) && all(x->x isa Integer,factors) && prod(factors)==S[mode] ||
        throw(ArgumentError("split factors must multiply to the original dimension"))
    strides = ntuple(i->D[mode]*prod(factors[1:i-1]),length(factors))
    Layout(Base.setindex(S,factors,mode),Base.setindex(D,strides,mode))
end

# ── layout algebra ───────────────────────────────────────────────────────────
# CuTe's algebra on static layouts, following include/cute/layout.hpp and swizzle.hpp
# of the pinned CUTLASS checkout (dev/cutlass-reference, fec108a5). Every function
# runs at generation time on type-level shapes and strides; runtime stride leaves
# have no algebra and are rejected. A layout with an integer shape is CuTe's
# "integral" rank-1 layout, a 1-tuple shape a rank-1 tuple.

flatten_tuple(x) = (x,)
flatten_tuple(t::Tuple) = isempty(t) ? () : (flatten_tuple(first(t))..., flatten_tuple(Base.tail(t))...)
wrap_tuple(x) = (x,)
wrap_tuple(t::Tuple) = t
unwrap_tuple(t::Tuple) = length(t) == 1 ? unwrap_tuple(only(t)) : t
unwrap_tuple(x) = x

function algebra_strides(l::Layout)
    static_stride(layout_stride(l)) || throw(ArgumentError("layout algebra needs static strides"))
    flatten_tuple(layout_stride(l))
end

"Mode `i` of `l` (CuTe `layout<i>`); an integral layout is its own only mode."
layout_mode(l::Layout, i::Integer) = shape_mode(layout_shape(l), layout_stride(l), i)
shape_mode(s::Tuple, d::Tuple, i) = Layout(s[i], d[i])
shape_mode(s, d, i) = i == 1 ? Layout(s, d) : throw(BoundsError(Layout(s, d), i))
layout_mode(l::Layout, i::Integer, j::Integer...) = layout_mode(layout_mode(l, i), j...)
layout_modes(l::Layout) = ntuple(i -> layout_mode(l, i), layout_rank(l))
"Concatenate layouts as the modes of one (CuTe `make_layout(layouts...)`)."
make_layout(ls::Layout...) = Layout(map(layout_shape, ls), map(layout_stride, ls))
flatten(l::Layout) = Layout(flatten_tuple(layout_shape(l)), flatten_tuple(layout_stride(l)))

# The first `length(guide)` modes of `l` through `f(mode, guide[i])`, the rest unchanged
# (CuTe `transform_layout(layout, guide, f)`).
function transform_modes(f, l::Layout, guide::Tuple)
    r = layout_rank(l)
    length(guide) <= r || throw(ArgumentError("a tiler has more modes than the layout"))
    make_layout(ntuple(i -> f(layout_mode(l, i), guide[i]), length(guide))...,
                ntuple(i -> layout_mode(l, length(guide) + i), r - length(guide))...)
end

# CuTe detail::bw_coalesce over flat shape `s` and stride `d`, from the back, starting
# with the front mode (shape0, stride0).
function back_coalesce(s::Tuple, d::Tuple, shape0, stride0)
    shapes = [shape0]; strides = [stride0]
    for i in length(s)-1:-1:1
        if s[i] == 1
        elseif length(shapes) == 1 && shapes[1] == 1
            shapes[1], strides[1] = s[i], d[i]
        elseif s[i] * d[i] == strides[1]
            shapes[1] *= s[i]; strides[1] = d[i]
        else
            pushfirst!(shapes, s[i]); pushfirst!(strides, d[i])
        end
    end
    length(shapes) == 1 || return Layout(Tuple(shapes), Tuple(strides))
    shapes[1] == 1 ? Layout(1, 0) : Layout(shapes[1], strides[1])
end

"""CuTe `coalesce`: the same function of a one-dimensional coordinate with the fewest
modes, depth at most one. With a `profile` tuple, coalesce each corresponding mode."""
function coalesce(l::Layout)
    s = flatten_tuple(layout_shape(l)); d = algebra_strides(l)
    back_coalesce(s, d, s[end], d[end])
end
coalesce(l::Layout, profile::Tuple) = transform_modes(coalesce, l, profile)
coalesce(l::Layout, profile) = coalesce(l)
# CuTe detail::coalesce_x: also keeps the function past the domain (a final size-1
# mode carries the stride an extension continues with).
function coalesce_x(l::Layout)
    s = flatten_tuple(layout_shape(l)); d = algebra_strides(l)
    back_coalesce(s, d, s[end] == 1 ? 2 : s[end], d[end])
end

filter_zeros(s::Integer, d) = d == 0 ? 1 : s
filter_zeros(s::Tuple, d::Tuple) = map(filter_zeros, s, d)
"CuTe `filter_zeros`: size one for every stride-zero mode."
filter_zeros(l::Layout) = Layout(filter_zeros(layout_shape(l), layout_stride(l)), layout_stride(l))
"CuTe `filter`: coalesce without stride-zero and size-one modes."
filter_layout(l::Layout) = coalesce(filter_zeros(l))

"""CuTe `composition(a, b)`: the layout `r` congruent with `b` with `r(c) == a(b(c))` for
every coordinate `c` of `b`. `b` may also be an integer `n` (the layout `n:1`), `:`, or
a tiler: a tuple of those applied to the corresponding modes of `a`, whose other modes
are dropped. Throws where CuTe's divisibility conditions fail. A swizzled or padded
`a` keeps its offset function outside and composes its inner layout."""
composition(a::Layout, b::Layout) = divisible(divisible_composition(a, b))
composition(a::Layout, b::Integer) =
    (flat = coalesce_x(a); divisible(composition_impl(layout_shape(flat), layout_stride(flat), b, 1)))
divisible(l::Layout) = l
divisible(::Nothing) = throw(ArgumentError("composition: divisibility condition"))
"""The composition of `a` and `b`, or `nothing` where CuTe's divisibility conditions fail."""
function divisible_composition(a::Layout, b::Layout)
    algebra_strides(b)
    flat = coalesce_x(a)
    composition_impl(layout_shape(flat), layout_stride(flat), layout_shape(b), layout_stride(b))
end
composition(a::Layout, ::Colon) = a
function composition(a::Layout, tiler::Tuple)
    length(tiler) <= layout_rank(a) || throw(ArgumentError("a tiler has more modes than the layout"))
    make_layout(ntuple(i -> composition(layout_mode(a, i), tiler[i]), length(tiler))...)
end
composition(a::ComposedLayout, b) = ComposedLayout(a.outer, composition(a.inner, b))
composition(sw::Swizzle, b::Union{Layout,ComposedLayout}) = ComposedLayout(sw, b)
composition(pad::BlockPad, b::Union{Layout,ComposedLayout}) = ComposedLayout(pad, b)

function composition_impl(ls, ld, rs::Tuple, rd::Tuple)
    modes = map((s, d) -> composition_impl(ls, ld, s, d), rs, rd)
    any(isnothing, modes) ? nothing : make_layout(modes...)
end
composition_impl(ls::Integer, ld::Integer, rs::Integer, rd::Integer) = Layout(rs, rd * ld)
function composition_impl(ls::Tuple, ld::Tuple, rs::Integer, rd::Integer)
    rd == 0 && return Layout(rs, 0)
    result_shape = Int[]; result_stride = Int[]
    rest_shape, rest_stride = rs, rd
    for i in 1:length(ls)-1
        curr_shape, curr_stride = ls[i], ld[i]
        rest_stride % curr_shape == 0 || rest_stride < curr_shape || return nothing
        next_shape = cld(curr_shape, abs(rest_stride))
        next_stride = cld(abs(rest_stride), curr_shape) * sign(rest_stride)
        if next_shape == 1 || rest_shape == 1
            rest_stride = next_stride
        else
            new_shape = min(next_shape, rest_shape)
            rest_shape % new_shape == 0 || return nothing
            push!(result_shape, new_shape); push!(result_stride, rest_stride * curr_stride)
            rest_shape ÷= new_shape; rest_stride = next_stride
        end
    end
    isempty(result_shape) && return Layout(rest_shape, rest_stride * ld[end])
    rest_shape == 1 && return Layout(unwrap_tuple(Tuple(result_shape)), unwrap_tuple(Tuple(result_stride)))
    Layout((result_shape..., rest_shape), (result_stride..., rest_stride * ld[end]))
end

# CuTe detail::complement_prefix of a filtered flat layout.
function complement_prefix(s::Tuple, d::Tuple)
    shape = collect(s); stride = collect(d)
    result_shape = Int[]; result_stride = Int[1]
    for _ in 1:length(s)-1
        m = argmin(stride)
        new_shape = stride[m] ÷ result_stride[end]
        new_shape == 0 && throw(ArgumentError("complement of a non-injective layout"))
        push!(result_shape, new_shape); push!(result_stride, stride[m] * shape[m])
        deleteat!(shape, m); deleteat!(stride, m)
    end
    new_shape = only(stride) ÷ result_stride[end]
    new_shape == 0 && throw(ArgumentError("complement of a non-injective layout"))
    push!(result_shape, new_shape)
    Tuple(result_shape), Tuple(result_stride), only(stride) * only(shape)
end

"""CuTe `complement(a, cotarget)`: the ordered layout of the repetitions of `a` that,
concatenated with `a`, covers `cotarget` elements with disjoint offsets. Without a
cotarget the result ends in a size-one mode whose stride extends it past `a`'s cosize."""
function complement(a::Layout, cotarget::Integer)
    f = filter_layout(a)
    layout_stride(f) == 0 && return Layout(cotarget)
    rs, rd, nd = complement_prefix(wrap_tuple(layout_shape(f)), wrap_tuple(layout_stride(f)))
    coalesce(Layout((rs..., cld(cotarget, nd)), (rd..., nd)))
end
function complement(a::Layout)
    f = filter_layout(a)
    layout_stride(f) == 0 && return Layout(1, 1)
    rs, rd, nd = complement_prefix(wrap_tuple(layout_shape(f)), wrap_tuple(layout_stride(f)))
    r = coalesce(Layout(rs, rd))
    layout_size(r) == 1 && return Layout(1, nd)
    Layout((wrap_tuple(layout_shape(r))..., 1), (wrap_tuple(layout_stride(r))..., nd))
end

prefix_products(s::Tuple) = (p = 1; ntuple(i -> (q = p; p *= s[i]; q), length(s)))

"""CuTe `right_inverse(a)`: the largest compact `r` with `a(r(i)) == i`, so that
`composition(a, r)` is the identity layout of `r`'s shape."""
function right_inverse(a::Layout)
    c = coalesce(a); s = wrap_tuple(layout_shape(c)); d = wrap_tuple(layout_stride(c))
    pre = prefix_products(s)
    shapes = [1]; strides = [0]; current = 1
    for i in sortperm(collect(d))
        d[i] == current || continue
        push!(shapes, s[i]); push!(strides, pre[i]); current = s[i] * d[i]
    end
    coalesce(Layout(Tuple(shapes), Tuple(strides)))
end

"""CuTe `left_inverse(a)` (a quasi-inverse): `a(r(a(i))) == a(i)`, so `r(a(i)) == i`
for an injective `a`."""
function left_inverse(a::Layout)
    c = coalesce(a); s = wrap_tuple(layout_shape(c)); d = wrap_tuple(layout_stride(c))
    pre = prefix_products(s)
    order = sortperm(collect(d))
    shapes = Int[]; strides = [0]
    for i in order
        d[i] == 0 && continue
        d[i] % prod(shapes; init=1) == 0 || throw(ArgumentError("left inverse divisibility condition"))
        push!(shapes, d[i] ÷ prod(shapes; init=1)); push!(strides, pre[i])
    end
    coalesce(Layout((shapes..., s[last(order)]), Tuple(strides)))
end

"""CuTe `logical_divide(a, tiler)`: `a ∘ (tiler, complement(tiler))`, so mode 1 of the
result holds the elements `tiler` selects and mode 2 their repetitions. A tuple tiler
divides by mode; an integer `n` is the tiler `n:1`."""
logical_divide(a::Layout, tiler::Layout) =
    composition(a, make_layout(tiler, complement(tiler, layout_size(a))))
logical_divide(a::Layout, tiler::Integer) = logical_divide(a, Layout(tiler, 1))
logical_divide(a::Layout, ::Colon) = a
logical_divide(a::Layout, tiler::Tuple) = transform_modes(logical_divide, a, tiler)

# CuTe zip2_by: ((A,a),((B,b),(C,c)),d) guided by (X,(X,X)) is ((A,(B,C)),(a,(b,c),d)).
zip2_by(t::Tuple, guide) = (length(t) == 2 || throw(ArgumentError("a divided mode must have rank two")); t)
function zip2_by(t::Tuple, guide::Tuple)
    split = ntuple(i -> zip2_by(t[i], guide[i]), length(guide))
    (map(first, split), (map(last, split)..., t[length(guide)+1:end]...))
end
tile_unzip(l::Layout, tiler) =
    Layout(zip2_by(layout_shape(l), tiler), zip2_by(layout_stride(l), tiler))

"CuTe `zipped_divide`: `((tile modes...), (rest modes...))`."
zipped_divide(a::Layout, tiler) = tile_unzip(logical_divide(a, tiler), tiler)
"CuTe `tiled_divide`: `((tile modes...), rest modes...)`."
tiled_divide(a::Layout, tiler) = (z = zipped_divide(a, tiler);
    make_layout(layout_mode(z, 1), layout_modes(layout_mode(z, 2))...))
"CuTe `flat_divide`: `(tile modes..., rest modes...)`."
flat_divide(a::Layout, tiler) = (z = zipped_divide(a, tiler);
    make_layout(layout_modes(layout_mode(z, 1))..., layout_modes(layout_mode(z, 2))...))

"""CuTe `logical_product(a, tiler)`: `(a, complement(a) ∘ tiler)`, `a` repeated in the
pattern of `tiler`. A tuple tiler multiplies by mode."""
logical_product(a::Layout, tiler::Layout) = make_layout(a, composition(complement(a), tiler))
logical_product(a::Layout, tiler::Integer) = logical_product(a, Layout(tiler, 1))
logical_product(a::Layout, ::Colon) = a
logical_product(a::Layout, tiler::Tuple) = transform_modes(logical_product, a, tiler)
zipped_product(a::Layout, tiler) = tile_unzip(logical_product(a, tiler), tiler)
tiled_product(a::Layout, tiler) = (z = zipped_product(a, tiler);
    make_layout(layout_mode(z, 1), layout_modes(layout_mode(z, 2))...))
flat_product(a::Layout, tiler) = (z = zipped_product(a, tiler);
    make_layout(layout_modes(layout_mode(z, 1))..., layout_modes(layout_mode(z, 2))...))

# CuTe append<R>: pad a layout to rank R with 1:0 modes.
function append_rank(l::Layout, r::Integer)
    s, d = layout_shape(l), layout_stride(l)
    n = shape_rank(s)
    n == r && return l
    n < r || throw(ArgumentError("layout rank exceeds the target rank"))
    Layout((wrap_tuple(s)..., ntuple(_ -> 1, r - n)...), (wrap_tuple(d)..., ntuple(_ -> 0, r - n)...))
end
# CuTe zip(a, b): mode i of the result is (mode i of a, mode i of b).
zip_layouts(a::Layout, b::Layout) = zip_layouts(layout_shape(a), a, b)
zip_layouts(shape, a::Layout, b::Layout) = make_layout(make_layout(a, b))
function zip_layouts(shape::Tuple, a::Layout, b::Layout)
    layout_rank(a) == layout_rank(b) || throw(ArgumentError("zipped layouts must have equal ranks"))
    make_layout(ntuple(i -> make_layout(layout_mode(a, i), layout_mode(b, i)), layout_rank(a))...)
end
"""CuTe `blocked_product(block, tiler)`: `block` repeated over `tiler`, mode by mode, each
mode the block's then the tiler's (blocks stay contiguous)."""
function blocked_product(block::Layout, tiler::Layout)
    r = max(layout_rank(block), layout_rank(tiler))
    p = logical_product(append_rank(block, r), append_rank(tiler, r))
    zip_layouts(layout_mode(p, 1), layout_mode(p, 2))
end
"""CuTe `raked_product(block, tiler)`: like `blocked_product`, each mode the tiler's then
the block's, so the repetitions interleave (a cyclic distribution)."""
function raked_product(block::Layout, tiler::Layout)
    r = max(layout_rank(block), layout_rank(tiler))
    p = logical_product(append_rank(block, r), append_rank(tiler, r))
    zip_layouts(layout_mode(p, 2), layout_mode(p, 1))
end

"""CuTe `make_ordered_layout(shape, order)`: the compact layout of `shape` whose modes
take strides in increasing `order` (congruent with `shape`, or covering whole modes)."""
function make_ordered_layout(shape, order)
    leaves = flatten_tuple(map_leaves(shape_size, shape, order))
    orders = flatten_tuple(order)
    Layout(shape, ordered_strides(shape, order, leaves, orders))
end
map_leaves(f, s, o) = f(s)
map_leaves(f, s::Tuple, o::Tuple) = map((x, y) -> map_leaves(f, x, y), s, o)
ordered_strides(s, o::Integer, leaves, orders) =
    first(compact_strides(s, prod((leaves[i] for i in eachindex(orders) if orders[i] < o); init=1)))
ordered_strides(s::Tuple, o::Tuple, leaves, orders) =
    map((x, y) -> ordered_strides(x, y, leaves, orders), s, o)

"""CuTe `max_common_vector(a, b)`: how many consecutive elements `a` and `b` map to
consecutive offsets alike."""
function max_common_vector(a::Layout, b::Layout)
    common = coalesce(composition(a, right_inverse(b)))
    first(wrap_tuple(layout_stride(common))) == 1 ? first(wrap_tuple(layout_shape(common))) : 1
end

upcast_mode(s::Integer, d::Integer, n) = d == 0 ? (s, 0) :
    (d % n == 0 || n % d == 0 || throw(ArgumentError("upcast divisibility condition"));
     (cld(s, cld(n, d)), cld(d, n)))
upcast_mode(s::Tuple, d::Tuple, n) = (m = map((x, y) -> upcast_mode(x, y, n), s, d); (map(first, m), map(last, m)))
"CuTe `upcast`: the layout in units of `n` elements (stride-one modes shrink, others divide)."
upcast(l::Layout, n::Integer) = Layout(upcast_mode(layout_shape(l), algebra_stride_tree(l), n)...)
downcast_mode(s::Integer, d::Integer, n) = d == 1 ? (s * n, 1) : (s, d * n)
downcast_mode(s::Tuple, d::Tuple, n) = (m = map((x, y) -> downcast_mode(x, y, n), s, d); (map(first, m), map(last, m)))
"CuTe `downcast`: the layout in units of `1/n` elements (stride-one modes grow, others scale)."
downcast(l::Layout, n::Integer) = Layout(downcast_mode(layout_shape(l), algebra_stride_tree(l), n)...)
# A swizzle of units of 2^M elements permutes units of 2^M n of the finer ones.
function downcast(l::ComposedLayout{Swizzle{B,M,S}}, n::Integer) where {B,M,S}
    ispow2(n) || throw(ArgumentError("a swizzled layout downcasts by a power of two"))
    ComposedLayout(Swizzle{B,M+trailing_zeros(n),S}(), downcast(l.inner, n))
end
algebra_stride_tree(l::Layout) = (algebra_strides(l); layout_stride(l))

# CuTe make_swizzle<Y,Z>: the swizzle XORing the bits of mask y into those of mask z.
function make_swizzle(y::Integer, z::Integer)
    count_ones(y) == count_ones(z) || throw(ArgumentError("swizzle masks need equal bit counts"))
    b = count_ones(y); m = min(trailing_zeros(y), trailing_zeros(z)) % 32
    sw = Swizzle(b, m, trailing_zeros(y) - trailing_zeros(z))
    y | z == reduce(|, swizzle_masks(sw)) || throw(ArgumentError("masks are not one contiguous swizzle"))
    sw
end
"CuTe `composition` of two swizzles of the same shift: one swizzle."
function composition(a::Swizzle{B0,M0,S}, b::Swizzle{B1,M1,S}) where {B0,M0,B1,M1,S}
    (ya, za), (yb, zb) = swizzle_masks(a), swizzle_masks(b)
    make_swizzle(xor(ya, yb), xor(za, zb))
end

# ── copies ───────────────────────────────────────────────────────────────────

"""Map (thread,value,repetition) to a coordinate in a logical tensor tile."""
struct LogicalMap{L,Shape}
    layout::L
end
function LogicalMap(layout,shape::Tuple)
    shape_valid(shape) || throw(ArgumentError("logical dimensions must be positive"))
    length(layout_shape(layout)) == 3 || throw(ArgumentError("ownership map needs thread/value/repetition modes"))
    LogicalMap{typeof(layout),shape}(layout)
end
logical_shape(::LogicalMap{L,S}) where {L,S} = S
@inline (m::LogicalMap{L,S})(thread,value,repeat) where {L,S} = shape_coords(S,m.layout((thread,value,repeat)))

"""How a lowered copy addresses its repetitions, the rest mode of its partition.
[`UniformRepetitions`](@ref): CuTe's partition, repetition 0's lane offsets plus each
repetition's workgroup-uniform offset (Tensile's SGPR global read offsets; plan
validation proves every thread agrees). [`LaneRepetitions`](@ref): each repetition's
lane offsets on their own (Tensile's VGPR offsets)."""
abstract type RepetitionAddress end
struct UniformRepetitions <: RepetitionAddress end
struct LaneRepetitions <: RepetitionAddress end

"""
How a global copy's accesses relate to its operand, the bounds policy its atom carries.
[`Unguarded`](@ref): every access of every tile lies inside the operand (an exact plan).
[`Guarded`](@ref): the tiles at the operand's edges have accesses past it (an inexact plan),
and their K blocks lower as a [`BlockAccess`](@ref) says.
"""
abstract type CopyBounds end
struct Unguarded <: CopyBounds end
struct Guarded <: CopyBounds end
copy_bounds(exact::Bool) = exact ? Unguarded() : Guarded()

"""
The K blocks a guarded copy lowers for, after Tensile's kernels (KernelWriterAssembly.py),
which keep every edge test out of the unrolled loop. [`Interior`](@ref): a block of a tile
inside the operand, read as an exact copy. [`Shifted`](@ref): a whole K block of a tile at
the M or N edge. An access in one row of the operand is moved back inside it once per tile
(`graShift`'s clamp of the free-dimension offsets) and then fetches as an interior one; an
element of a gather across rows is a `Shaders.bounded_load` from the block's origin, its
limit the operand's end (CuTe's per-access predicate). What a row past the operand reads
only reaches rows or columns of C that the edge epilogue drops. [`Residue`](@ref): the final K block, partly past K; each
access is a `Shaders.bounded_load` from the block's origin, its K predicate folded into the
offset (CuTe's residue tile; Tensile's tail loop and buffer limit), so the elements past K
read zero.
"""
abstract type BlockAccess end
struct Interior <: BlockAccess end
struct Shifted <: BlockAccess end
struct Residue <: BlockAccess end
"Whether a copy of these bounds has blocks of this access: an unguarded one only interior blocks."
lowers(::Guarded, ::BlockAccess) = true
lowers(::Unguarded, ::Interior) = true
lowers(::Unguarded, ::BlockAccess) = false
# The symbols of a block's copy program; an interior one keeps the exact copy's names.
access_tag(::Interior) = Symbol("")
access_tag(::Shifted) = :shifted
access_tag(::Residue) = :residue

"""
    GlobalLoad(width; alignment_bytes = 1, repetitions = LaneRepetitions(), bounds = Unguarded())

The global-to-register copy atom: `width` consecutive source elements per load,
`alignment_bytes` their required byte alignment, the repetitions addressed per
[`RepetitionAddress`](@ref) `repetitions`, the operand's edges handled per
[`CopyBounds`](@ref) `bounds`.
"""
struct GlobalLoad{Width,Alignment,Repetitions,Bounds} end
function GlobalLoad(width::Integer; alignment_bytes::Integer=1, repetitions::RepetitionAddress=LaneRepetitions(),
                    bounds::CopyBounds=Unguarded())
    width > 0 && alignment_bytes > 0 && ispow2(alignment_bytes) ||
        throw(ArgumentError("copy width must be positive and alignment a power of two"))
    GlobalLoad{Int(width),Int(alignment_bytes),repetitions,bounds}()
end

"""
    GlobalStore(width = 1; bounds = Unguarded())

The epilogue's register-to-global atom: `width` consecutive output elements per store, the
output's edges handled per [`CopyBounds`](@ref) `bounds`. A guarded store at C's edge is a
`Shaders.bounded_store!`, its predicate folded into the offset (CUTLASS's predicated output
iterator; Tensile's out-of-range store offset).
"""
struct GlobalStore{Width,Bounds} end
function GlobalStore(width::Integer=1; bounds::CopyBounds=Unguarded())
    width > 0 || throw(ArgumentError("a store atom holds a positive number of elements"))
    GlobalStore{Int(width),bounds}()
end
atom_bounds(::GlobalStore{W,B}) where {W,B} = B

"""The source layout of an operand tile of `shape` (rows, K): its element `(r, k)` at
`r*xr + k*xk`, the operand's runtime strides `(xr, xk)`."""
operand_source(shape::NTuple{2,Int}) = Layout(shape, (RuntimeStride{1}(), RuntimeStride{2}()))
"""The names a kernel binds a source's run-time entries to, after the GEMM's own
(`shape_bindings`): none for a matrix, whose offset and strides are the GEMM's."""
source_names(::Layout) = ()

"""The offset of type `U` that a `Shaders.bounded_load` or `bounded_store!` leaves untouched:
past every limit."""
outside(::Type{U}) where {U<:Unsigned} = typemax(U)

"""
    SharedStore(width = nothing)

The register-to-shared copy atom: `width` consecutive shared elements per store, whose
values may come from several repetitions of a thread. `nothing`: the widest unit, of
at least two elements, that every thread's values fill.
"""
struct SharedStore{Width} end
SharedStore(width::Nothing=nothing) = SharedStore{nothing}()
SharedStore(width::Integer) = width > 0 && ispow2(width) ? SharedStore{Int(width)}() :
    throw(ArgumentError("a shared store atom holds a positive power of two of elements"))

"""
    CopyPlan(map, source, destination, load::GlobalLoad, store::SharedStore = SharedStore())

One logical coverage map with independent physical source/destination maps, copied
through registers by the atoms `load` and `store`. Destination values may scatter.
Construction records a plan; `validate_copy` proves tile coverage and
`copy_vector_legal` checks a concrete transfer's alignment/contiguity using its
mandatory `source_base_bytes` address. Neither treats metadata as pointer proof. Zero is
useful only for relative CPU proofs where the caller already knows that the actual base
is suitably aligned.
"""
struct CopyPlan{Map,Source,Destination,Load,Store}
    map::Map
    source::Source
    destination::Destination
end
CopyPlan(map,source,destination,load::GlobalLoad,store::SharedStore=SharedStore()) =
    CopyPlan{typeof(map),typeof(source),typeof(destination),load,store}(map,source,destination)
copy_load(::CopyPlan{M,S,D,L}) where {M,S,D,L} = L
copy_store(::CopyPlan{M,S,D,L,T}) where {M,S,D,L,T} = T
atom_width(::GlobalLoad{W}) where W = W
atom_width(::SharedStore{W}) where W = W
atom_alignment(::GlobalLoad{W,A}) where {W,A} = A
atom_repetitions(::GlobalLoad{W,A,R}) where {W,A,R} = R
atom_bounds(::GlobalLoad{W,A,R,B}) where {W,A,R,B} = B
copy_bounds(p::CopyPlan) = atom_bounds(copy_load(p))
copy_width(p::CopyPlan) = atom_width(copy_load(p))
copy_alignment(p::CopyPlan) = atom_alignment(copy_load(p))
copy_repetitions(p::CopyPlan) = atom_repetitions(copy_load(p))
copy_store_width(p::CopyPlan) = atom_width(copy_store(p))
@inline source_offset(p::CopyPlan,t,v,r,runtime::Tuple=()) = p.source(p.map(t,v,r),runtime)
@inline destination_offset(p::CopyPlan,t,v,r,runtime::Tuple=()) = p.destination(p.map(t,v,r),runtime)

function copy_vector_legal(p::CopyPlan,t,v,r; source_base_bytes, runtime_strides=(),element_bytes=1)
    threads,values,repeats = map(shape_size,layout_shape(p.map.layout))
    w = copy_width(p)
    element_bytes > 0 && 0 <= t < threads && 0 <= r < repeats && v >= 0 && v+w <= values || return false
    base = source_offset(p,t,v,r,runtime_strides)
    rem(source_base_bytes+base*element_bytes,copy_alignment(p))==0 || return false
    all(i->source_offset(p,t,v+i,r,runtime_strides)==base+i,0:w-1)
end

# Host-side legality proof. Read-only operand ownership may replicate elements,
# but a cooperative COPY must cover each destination logical element once.
function validate_copy(p::CopyPlan; runtime_strides=(),source_elements=layout_span(p.source,runtime_strides),
                       destination_elements=layout_span(p.destination,runtime_strides))
    all(s->s>=0,runtime_strides) || throw(ArgumentError("negative runtime strides are not supported by this copy plan"))
    domain = map(shape_size,layout_shape(p.map.layout))
    logical_count = shape_size(logical_shape(p.map))
    seen_logical = Set{Int}(); seen_destination = Set{Int}()
    for r in 0:domain[3]-1, v in 0:domain[2]-1, t in 0:domain[1]-1
        flat = p.map.layout((t,v,r))
        0 <= flat < logical_count || throw(ArgumentError("copy ownership escapes logical tile"))
        flat ∉ seen_logical || throw(ArgumentError("duplicate logical copy ownership"))
        src = source_offset(p,t,v,r,runtime_strides)
        dst = destination_offset(p,t,v,r,runtime_strides)
        0 <= src < source_elements || throw(ArgumentError("source copy offset out of bounds"))
        0 <= dst < destination_elements || throw(ArgumentError("destination copy offset out of bounds"))
        dst ∉ seen_destination || throw(ArgumentError("overlapping destination writes"))
        push!(seen_logical,flat); push!(seen_destination,dst)
    end
    length(seen_logical)==logical_count || throw(ArgumentError("copy does not cover logical tile"))
    true
end
