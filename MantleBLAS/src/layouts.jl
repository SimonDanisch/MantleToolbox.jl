# Layouts describe zero-based logical coordinates and ELEMENT offsets. Only
# transfer alignment uses bytes. These descriptors are immutable/isbits and do
# not own memory or expose opaque cooperative-matrix component order.

struct RuntimeStride{Slot} end
RuntimeStride(slot::Integer) = slot > 0 ? RuntimeStride{Int(slot)}() :
    throw(ArgumentError("runtime stride slots are one-based"))

_layout_size(s::Integer) = s
_layout_size(s::Tuple) = prod(map(_layout_size, s))
_layout_shape_valid(s::Integer) = s > 0
_layout_shape_valid(s::Tuple) = !isempty(s) && all(_layout_shape_valid, s)
_layout_congruent(s::Integer, d::Union{Integer,RuntimeStride}) = true
_layout_congruent(s::Tuple, d::Tuple) = length(s) == length(d) && all(map(_layout_congruent, s, d))
_layout_congruent(s, d) = false
_stride_valid(d::Integer) = d >= 0
_stride_valid(::RuntimeStride{S}) where S = S isa Integer && S > 0
_stride_valid(d::Tuple) = all(_stride_valid, d)

"""Static nested shape/stride map. Runtime strides are explicit `RuntimeStride{slot}()` leaves."""
struct Layout{Shape,Stride} end
function Layout(shape, stride)
    _layout_shape_valid(shape) || throw(ArgumentError("layout dimensions must be positive"))
    _layout_congruent(shape, stride) || throw(ArgumentError("shape and stride must have identical structure"))
    _stride_valid(stride) || throw(ArgumentError("strides must be nonnegative or runtime stride slots"))
    Layout{shape,stride}()
end
layout_shape(::Layout{S}) where S = S
layout_size(l::Layout) = _layout_size(layout_shape(l))

@inline _resolve_stride(d::Integer, runtime::Tuple) = d
@inline _resolve_stride(::RuntimeStride{S}, runtime::Tuple) where S = runtime[S]
@inline _layout_offset(c::Integer, s::Integer, d::Integer, runtime) = c * oftype(c,d)
@inline _layout_offset(c::Integer, s::Integer, d::RuntimeStride, runtime) = c * _resolve_stride(d,runtime)
@inline _layout_offset(c::Tuple, s::Tuple, d::Tuple, runtime) = reduce(+,map((x,y,z)->_layout_offset(x,y,z,runtime), c,s,d))
@inline function _layout_offset(c::Integer, s::Tuple, d::Tuple, runtime)
    headsize = oftype(c,_layout_size(first(s)))
    x = _layout_offset(rem(c, headsize), first(s), first(d), runtime)
    length(s) == 1 && return x
    x + _layout_offset(div(c, headsize), Base.tail(s), Base.tail(d), runtime)
end
@inline (l::Layout{S,D})(coord, runtime::Tuple=()) where {S,D} = _layout_offset(coord,S,D,runtime)

@inline _layout_coords(s::Integer, i::Integer) = i
@inline function _layout_coords(s::Tuple, i::Integer)
    n = oftype(i,_layout_size(first(s)))
    h = _layout_coords(first(s), rem(i,n))
    length(s) == 1 && return (h,)
    (h, _layout_coords(Base.tail(s),div(i,n))...)
end
layout_coords(l::Layout, i::Integer) = _layout_coords(layout_shape(l),i)
_coord_inbounds(s::Integer,c::Integer) = 0 <= c < s
_coord_inbounds(s::Tuple,c::Tuple) = length(s) == length(c) && all(map(_coord_inbounds,s,c))
_coord_inbounds(s::Tuple,c::Integer) = 0 <= c < _layout_size(s)
layout_inbounds(l::Layout,c) = _coord_inbounds(layout_shape(l),c)

function _layout_span(s::Integer,d,runtime)
    stride = _resolve_stride(d,runtime)
    stride >= 0 || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    (s-1)*stride
end
_layout_span(s::Tuple,d::Tuple,runtime) = sum(map((x,y)->_layout_span(x,y,runtime),s,d))
layout_span(::Layout{S,D}, runtime::Tuple=()) where {S,D} = 1+_layout_span(S,D,runtime)

"""Insert `pad` ELEMENTS after every `block` ELEMENTS of a flat offset."""
struct BlockPad{Block,Pad} end
function BlockPad(block::Integer,pad::Integer)
    block > 0 && pad >= 0 || throw(ArgumentError("block must be positive and padding nonnegative"))
    BlockPad{Int(block),Int(pad)}()
end
@inline (::BlockPad{B,P})(offset::Integer, runtime::Tuple=()) where {B,P} = offset + div(offset,oftype(offset,B))*oftype(offset,P)

struct ComposedLayout{Outer,Inner}
    outer::Outer
    inner::Inner
end
compose_layout(outer,inner) = ComposedLayout(outer,inner)
@inline (l::ComposedLayout)(coord,runtime::Tuple=()) = l.outer(l.inner(coord,runtime),runtime)
layout_shape(l::ComposedLayout) = layout_shape(l.inner)
layout_size(l::ComposedLayout) = layout_size(l.inner)
layout_coords(l::ComposedLayout,i::Integer) = layout_coords(l.inner,i)
layout_inbounds(l::ComposedLayout,c) = layout_inbounds(l.inner,c)
function layout_span(l::ComposedLayout,runtime::Tuple=())
    all(s->s>=0,runtime) || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    maximum(l(i,runtime) for i in 0:layout_size(l)-1)+1
end
layout_span(l::ComposedLayout{<:BlockPad},runtime::Tuple=()) = l.outer(layout_span(l.inner,runtime)-1)+1

_layout_static_stride(::Integer)=true
_layout_static_stride(::RuntimeStride)=false
_layout_static_stride(d::Tuple)=all(_layout_static_stride,d)
_blockpad_remainder_span(s::Integer,d::Integer,b)=big(s-1)*rem(d,b)
_blockpad_remainder_span(s::Tuple,d::Tuple,b)=sum(map((x,y)->_blockpad_remainder_span(x,y,b),s,d))
_blockpad_affine_stride(d::Integer,b,p)=big(d)+big(p)*div(d,b)
_blockpad_affine_stride(d::Tuple,b,p)=map(x->_blockpad_affine_stride(x,b,p),d)
_layout_machine_stride(d::Integer)=d<=typemax(Int)
_layout_machine_stride(d::Tuple)=all(_layout_machine_stride,d)
_layout_int_stride(d::Integer)=Int(d)
_layout_int_stride(d::Tuple)=map(_layout_int_stride,d)

"""Simplify a layout while preserving offsets within its declared coordinate domain.

For `BlockPad ∘ Layout`, an affine result exists when the sum of all bounded
stride remainders cannot carry into another padding block. The proof uses the
static nested shape, not assumptions about a GPU's lanes or matrix fragments.
Runtime strides and domains that may carry retain the original composition.
This is a construction-time transformation; it performs no per-access checks.
"""
simplify_layout(l)=l
function simplify_layout(l::ComposedLayout{BlockPad{B,P},Layout{S,D}}) where {B,P,S,D}
    P==0 && return l.inner
    _layout_static_stride(D) || return l
    _blockpad_remainder_span(S,D,B)<B || return l
    strides=_blockpad_affine_stride(D,B,P)
    _layout_machine_stride(strides) || return l
    Layout(S,_layout_int_stride(strides))
end

"Composition of independent logical coordinate maps with a physical memory map."
struct CoordinateLayout{Memory,Maps}
    memory::Memory
    maps::Maps
end
@inline (l::CoordinateLayout)(coord,runtime::Tuple=()) =
    l.memory(map(m->m(coord,runtime),l.maps),runtime)
layout_shape(l::CoordinateLayout)=layout_shape(first(l.maps))
layout_size(l::CoordinateLayout)=_layout_size(layout_shape(l))
layout_coords(l::CoordinateLayout,i::Integer)=_layout_coords(layout_shape(l),i)
layout_inbounds(l::CoordinateLayout,c)=_coord_inbounds(layout_shape(l),c)
function layout_span(l::CoordinateLayout,runtime::Tuple=())
    all(s->s>=0,runtime) || throw(ArgumentError("negative runtime strides are not supported by this layout plan"))
    maximum(l(i,runtime) for i in 0:layout_size(l)-1)+1
end

_layout_strides(::Layout{S,D}) where {S,D}=D
function _weighted_layout_strides(strides::Tuple,weights::Tuple)
    first(strides) isa Integer && return sum(map((d,w)->big(d)*w,strides,weights))
    ntuple(i->_weighted_layout_strides(map(d->d[i],strides),weights),length(first(strides)))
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
    _compose_coordinate_layout(memory,maps)
end
_compose_coordinate_layout(memory,maps)=CoordinateLayout(memory,maps)
function _compose_coordinate_layout(memory::Layout{S,D},maps) where {S,D}
    all(x->x isa Integer,D) && all(m->m isa Layout && _layout_static_stride(_layout_strides(m)),maps) ||
        return CoordinateLayout(memory,maps)
    strides=_weighted_layout_strides(map(_layout_strides,maps),D)
    _layout_machine_stride(strides) || return CoordinateLayout(memory,maps)
    Layout(layout_shape(first(maps)),_layout_int_stride(strides))
end
function _compose_coordinate_layout(memory::ComposedLayout,maps)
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
    _layout_shape_valid(factors) && all(x->x isa Integer,factors) && prod(factors)==S[mode] ||
        throw(ArgumentError("split factors must multiply to the original dimension"))
    strides = ntuple(i->D[mode]*prod(factors[1:i-1]),length(factors))
    Layout(Base.setindex(S,factors,mode),Base.setindex(D,strides,mode))
end

"""Map (thread,value,repetition) to a coordinate in a logical tensor tile."""
struct LogicalMap{L,Shape}
    layout::L
end
function LogicalMap(layout,shape::Tuple)
    _layout_shape_valid(shape) || throw(ArgumentError("logical dimensions must be positive"))
    length(layout_shape(layout)) == 3 || throw(ArgumentError("ownership map needs thread/value/repetition modes"))
    LogicalMap{typeof(layout),shape}(layout)
end
logical_shape(::LogicalMap{L,S}) where {L,S} = S
@inline (m::LogicalMap{L,S})(thread,value,repeat) where {L,S} = _layout_coords(S,m.layout((thread,value,repeat)))

"""One logical coverage map with independent physical source/destination maps.

`width` is a source vector's element count; `alignment_bytes` is its required
byte alignment. Destination values may scatter. Construction records a plan;
`validate_copy` proves tile coverage and `copy_vector_legal` checks a concrete
transfer's alignment/contiguity using its mandatory `source_base_bytes` address.
Neither treats metadata as pointer proof. Zero is useful only for relative CPU
proofs where the caller already knows that the actual base is suitably aligned.

`bases=:shared` lowers every repetition from repetition 0's per-lane source and
destination offsets plus a workgroup-uniform offset (Tensile's one address
register per operand with constant offsets); plan validation must prove that
every thread agrees. `:per_repetition` computes each repetition's lane offsets.

`stores=:gathered` writes shared memory in the widest units a thread's values fill,
gathering values of several repetitions in registers where the destination interleaves
them. `:separate` writes each repetition's consecutive values on their own, down to
single elements, so shared memory does the interleaving instead of register moves.
"""
struct CopyPlan{Map,Source,Destination,Width,Alignment,Bases,Stores}
    map::Map
    source::Source
    destination::Destination
end
function CopyPlan(map,source,destination; width::Integer=1,alignment_bytes::Integer=1,bases::Symbol=:per_repetition,
                  stores::Symbol=:gathered)
    width > 0 && alignment_bytes > 0 && ispow2(alignment_bytes) ||
        throw(ArgumentError("copy width must be positive and alignment a power of two"))
    bases in (:per_repetition,:shared) || throw(ArgumentError("copy bases must be :per_repetition or :shared"))
    stores in (:gathered,:separate) || throw(ArgumentError("copy stores must be :gathered or :separate"))
    CopyPlan{typeof(map),typeof(source),typeof(destination),Int(width),Int(alignment_bytes),bases,stores}(map,source,destination)
end
copy_width(::CopyPlan{M,S,D,W}) where {M,S,D,W} = W
copy_alignment(::CopyPlan{M,S,D,W,A}) where {M,S,D,W,A} = A
copy_bases(::CopyPlan{M,S,D,W,A,B}) where {M,S,D,W,A,B} = B
copy_stores(::CopyPlan{M,S,D,W,A,B,T}) where {M,S,D,W,A,B,T} = T
@inline source_offset(p::CopyPlan,t,v,r,runtime::Tuple=()) = p.source(p.map(t,v,r),runtime)
@inline destination_offset(p::CopyPlan,t,v,r,runtime::Tuple=()) = p.destination(p.map(t,v,r),runtime)

function copy_vector_legal(p::CopyPlan,t,v,r; source_base_bytes, runtime_strides=(),element_bytes=1)
    threads,values,repeats = map(_layout_size,layout_shape(p.map.layout))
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
    domain = map(_layout_size,layout_shape(p.map.layout))
    logical_count = _layout_size(logical_shape(p.map))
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
