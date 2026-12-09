# The plan of a GEMM kernel: its tile, copies with their shared layouts, tiled MMA,
# pipeline and traversal. Every kernel is a plan, derived from the operation and the device
# facts (derive.jl). Memory coordinates are scalar elements; cooperative fragments remain
# opaque unless the atom's contract is mapped.

"""
    PipelinePlan(; depth, store_stage, phases, operand_slots)

A K loop in the terms of IREE's software pipelining (SPIRV/KernelConfig.cpp 492-498,
SPIRV/Passes.cpp 424-426 and 473-482): global loads run `depth` tiles ahead of the multiply;
`store_stage` 0 writes shared memory in the load's stage, so `depth + 1` shared buffers
rotate, and 1 writes it a stage later, so `depth` buffers hold the tiles and registers
carry the rest. `depth` 0 copies each tile before multiplying it, through one buffer. Each
tile multiplies in `phases` K steps whose operand fragments occupy `operand_slots` register
slots, phase `p` slot `p % operand_slots`.

Lowered schedules (`pipeline_schedule`): depth 0 is Tensile's PrefetchGlobalRead=0; depth
1 with store stage 1 its PrefetchGlobalRead=1 with 1LDSBuffer (CUTLASS's two-stage mainloop);
depth `d` with store stage 0 a ring of `d+1` buffers (Tensile's two LDS buffers, CUTLASS's
multistage mainloop); depth 2 with store stage 1 PrefetchGlobalRead=2 through two buffers.
"""
struct PipelinePlan{Depth,StoreStage,Phases,OperandSlots} end
function PipelinePlan(; depth::Integer, store_stage::Integer, phases::Integer, operand_slots::Integer=phases)
    depth >= 0 && store_stage in (0, 1) && phases > 0 && 0 < operand_slots <= phases ||
        throw(ArgumentError("invalid pipeline depth, store stage, phases or operand slots"))
    # One buffer copies each tile before it multiplies it, whatever the store stage says.
    PipelinePlan{Int(depth),depth == 0 ? 1 : Int(store_stage),Int(phases),Int(operand_slots)}()
end
pipeline_params(::PipelinePlan{D,S,P,O}) where {D,S,P,O} =
    (; depth=D, store_stage=S, phases=P, operand_slots=O)
"Shared buffers of a pipeline: IREE's `getMultiBufferMemoryUsage` factor (KernelConfig.cpp 492-498)."
shared_buffers(p::PipelinePlan) = (q = pipeline_params(p); q.depth == 0 ? 1 : q.store_stage == 1 ? q.depth : q.depth + 1)
"Whether a pipeline fetches tiles ahead of the multiply into registers."
prefetches(p::PipelinePlan) = pipeline_params(p).depth > 0

struct TraversalPlan{Group,Stagger,StaggerStride} end
TraversalPlan(; group=1, stagger=0, stagger_stride=0) = TraversalPlan{group,stagger,stagger_stride}()
traversal_params(::TraversalPlan{G,S,D}) where {G,S,D} = (;group=G,stagger=S,stagger_stride=D)

"""One shared allocation holding every operand buffer at explicit ELEMENT offsets.

`extents=(a,b)` are one buffer's A and B tile elements and `bases[i]=(a,b)` place
buffer `i-1`. Construction proves every region lies inside `elements` and that no
two regions overlap, since all buffers of a rotating pipeline are live at once.
A plan without an arena keeps separate A and B allocations, each holding its
buffers contiguously.
"""
struct SharedArena{Elements,Extents,Bases} end
function SharedArena(elements::Integer,extents::NTuple{2,Integer},bases::Tuple)
    arena=SharedArena{Int(elements),map(Int,extents),map(b->map(Int,b),bases)}()
    check_shared_arena(arena)
    arena
end
arena_elements(::SharedArena{E}) where E = E
shared_buffer_count(::SharedArena{E,X,B}) where {E,X,B} = length(B)
storage_extents(extents::Tuple) = extents
storage_extents(::SharedArena{E,X}) where {E,X} = X
shared_elements(extents::Tuple,buffers) = buffers*sum(extents)
shared_elements(arena::SharedArena,buffers) = arena_elements(arena)
function check_shared_arena(::SharedArena{E,X,B}) where {E,X,B}
    X isa NTuple{2,Int} && all(>(0),X) && B isa Tuple && !isempty(B) &&
        all(b->b isa NTuple{2,Int},B) || throw(ArgumentError("arena needs positive A/B extents and an (A,B) base per buffer"))
    regions=[(b[i],b[i]+X[i]) for b in B for i in 1:2]
    all(r->0<=r[1] && r[2]<=E,regions) || throw(ArgumentError("shared arena region outside the allocation"))
    sort!(regions)
    all(i->regions[i][2]<=regions[i+1][1],1:length(regions)-1) ||
        throw(ArgumentError("shared arena regions overlap"))
    true
end

"""Tensile's two-buffer placement (SolutionStructs.py 4108–4124): A, then B, and the
second buffer at the next power of two, so switching buffers toggles one address bit."""
function pointer_swap_arena(extents::NTuple{2,Integer})
    a,b=extents; block=nextpow(2,a+b)
    SharedArena(block+a+b,extents,((0,a),(block,block+a)))
end

# Element offset of operand `op`'s tile in physical shared buffer `buffer`.
shared_offset(extents::Tuple,op,buffer::Integer) = buffer*extents[operand_index(op)]
shared_offset(::SharedArena{E,X,B},op,buffer::Integer) where {E,X,B} = B[buffer+1][operand_index(op)]
"""Generated offset, in units of `unit` elements, of `op`'s tile in physical `buffer`.
A runtime buffer selects among every buffer's constant offset."""
function shared_offset_code(storage,op,buffer::Integer,buffers,I;unit=1)
    0<=buffer<buffers || throw(UnsupportedPlan("shared buffer outside the pipeline's buffers"))
    offset=shared_offset(storage,op,buffer)
    offset%unit==0 || throw(UnsupportedPlan("shared offset is not a whole storage unit"))
    :($I($(offset÷unit)))
end
shared_offset_code(storage,op,buffer::Union{Symbol,Expr},buffers,I;unit=1) =
    foldr((b,rest)->:(ifelse($buffer==$I($b),$(shared_offset_code(storage,op,b,buffers,I;unit)),$rest)),0:buffers-2;
          init=shared_offset_code(storage,op,buffers-1,buffers,I;unit))
# Separate operand allocations are gemm_body's default; an arena replaces them.
shared_arena(::Tuple) = nothing
shared_arena(arena::SharedArena) = arena
shared_allocation(::Tuple,tile) = nothing
shared_allocation(arena::SharedArena,tile) = quote
    sA=KI.localmemory($(smemtype(tile)),Val(($(arena_elements(arena)÷sharedwidth(tile)),)))
    sB=sA
end

"""
    GemmPlan{Tile,A,B,Matrix,Pipeline,Traversal,Storage}

The one plan type every GEMM kernel lowers: the [`GemmTile`](@ref), the copies of A and B
(their [`CopyPlan`](@ref)s, shared layouts included), the tiled MMA, the
[`PipelinePlan`](@ref), the [`TraversalPlan`](@ref) and the shared storage (per-buffer
extents, or a [`SharedArena`](@ref)). [`derive`](@ref) builds them.
"""
struct GemmPlan{Tile,A,B,Matrix,Pipeline,Traversal,Storage}
    copy_a::A
    copy_b::B
    matrix::Matrix
    pipeline::Pipeline
    traversal::Traversal
end
function GemmPlan(tile::Type{<:GemmTile}, a::CopyPlan, b::CopyPlan; matrix, pipeline::PipelinePlan,
                  traversal::TraversalPlan, storage_elements=(storage_extent(a.destination),storage_extent(b.destination)))
    GemmPlan{tile,typeof(a),typeof(b),typeof(matrix),typeof(pipeline),typeof(traversal),storage_elements}(
        a,b,matrix,pipeline,traversal)
end
plan_tile(::GemmPlan{T}) where T = T
plan_placement(::GemmPlan{T,A,B,M,P,R,S}) where {T,A,B,M,P,R,S} = S
plan_storage(plan) = storage_extents(plan_placement(plan))
plan_buffers(plan) = shared_buffers(plan.pipeline)
plan_smem_len(plan,op) = plan_storage(plan)[operand_index(op)]÷sharedwidth(plan_tile(plan))
plan_copy(plan,op) = op===:A ? plan.copy_a : plan.copy_b
"Operand `op`'s shared tile, in elements of its (row, K) coordinates: its copy's destination."
shared_layout(plan,op) = plan_copy(plan,op).destination

"""The minor dimension of an affine shared tile, `:r` (its rows of M or N) or `:k`, and its
one other stride in elements: the layout an opaque fragment or a register tile reads."""
function shared_major(layout::Layout)
    d=layout_stride(layout)
    length(d)==2 && all(x->x isa Integer,d) && count(==(1),d)==1 ||
        throw(UnsupportedPlan("an opaque or register-tile operand needs an affine shared tile with one unit stride"))
    d[1]==1 ? (:r,d[2]) : (:k,d[1])
end
shared_major(layout) = throw(UnsupportedPlan("an opaque or register-tile operand needs an affine shared tile"))
vecdim(plan::GemmPlan,op::Symbol)=first(shared_major(shared_layout(plan,op)))
"""Storage vectors between rows of operand `op`'s affine shared tile."""
function smem_ld(plan::GemmPlan,op::Symbol)
    ld=last(shared_major(shared_layout(plan,op))); sw=sharedwidth(plan_tile(plan))
    ld%sw==0 || throw(UnsupportedPlan("shared rows must start at whole storage vectors"))
    ld÷sw
end

"""
    tile_copy_ownership(tile, op, V, vd; order, gather = 1) -> LogicalMap

Who copies what of a tile's operand `op` (R x K): blocks of `V` elements along `vd` (`:r` or
`:k`) by `gather` consecutive elements along the other dimension, numbered along `order`
first; pass `q` of thread `t` copies block `t + q*WG`, its `gather` vectors in consecutive
repetitions. That is Tensile's global read tile and unroll assignment (KernelWriter.py
4509-4565) as CuTe's composition of the block walk with the threads' and passes' layout; the
composition coalesces the walk, so a pass need not cover whole rows of blocks. A thread's
gathered vectors give it whole shared stores along the other dimension
([`shared_stores`](@ref)), as Tensile's paired A layout gathers two K values.
"""
function tile_copy_ownership(tile, op, V, vd; order=vd, gather=1)
    order in (:r,:k) && vd in (:r,:k) || throw(ArgumentError("copy order and vector dimension must be :r or :k"))
    R = op === :A ? bm(tile) : bn(tile); K = bk(tile); WG = wgsize(tile)
    block = vd === :r ? (V,gather) : (gather,V)
    R % block[1] == 0 && K % block[2] == 0 || throw(ArgumentError("copy vectors do not divide the tile"))
    grid = (R ÷ block[1], K ÷ block[2])             # blocks along r and k
    step = (block[1], R * block[2])                  # a block's step in the column-major tile
    walk = order === :r ? Layout(grid, step) : Layout(reverse(grid), reverse(step))
    passes, left = divrem(prod(grid), WG)
    left == 0 || throw(ArgumentError("copy tile does not divide the workgroup"))
    tq = composition(walk, Layout((WG, passes), (1, WG)))
    gathered = Layout(gather, vd === :r ? R : 1)   # consecutive elements along the other dimension
    repeats = gather == 1 ? (passes == 1 ? Layout(1, 0) : layout_mode(tq, 2)) :
              passes == 1 ? gathered : make_layout(gathered, layout_mode(tq, 2))
    LogicalMap(make_layout(layout_mode(tq, 1), Layout(V, vd === :r ? 1 : R), repeats), (R, K))
end

"""Whether blocks of `V` elements along `vd` by `gather` along the other dimension of an
`R x K` operand tile spread evenly over `WG` threads."""
copy_divides(R, K, V, vd, WG; gather=1) =
    (vd === :k ? K % V == 0 && R % gather == 0 : R % V == 0 && K % gather == 0) &&
    (R * K) % (V * gather) == 0 && (R * K ÷ (V * gather)) % WG == 0

"""
    copy_width(R, K, Tg, vd, WG, sw) -> Int

The elements one of `WG` threads copies per pass of an `R x K` operand tile: 16 bytes of the
input type `Tg` (IREE's `kMaxVectorNumBits`; CUTLASS's builders size a copy's value layout
by the operand's 128-bit alignment) where they spread evenly over the threads, else one
storage vector of `sw` elements; 0 where neither does.
"""
function copy_width(R, K, ::Type{Tg}, vd, WG, sw) where {Tg}
    for V in (16 ÷ sizeof(Tg), sw)
        copy_divides(R, K, V, vd, WG) && return V
    end
    0
end

"""
    copy_shape(R, K, Tg, contiguous, minor, WG, sw) -> (V, vd, gather)

How `WG` threads copy an `R x K` operand tile whose input is contiguous along `contiguous`
into a shared tile whose minor dimension is `minor`: `V`-element vectors along `vd`, each
thread `gather`ing that many of them along the other dimension. CuTe partitions one tiled
copy for both of its tensors; of its thread-value layouts this takes the first that spreads
evenly over the threads:
- where the dimensions agree, vectors along both ([`copy_width`](@ref));
- else vectors along `contiguous` (16 bytes, else 4 elements), gathered along `minor` until
  a thread holds whole shared storage vectors (`sw` elements) and stores each at once (a
  typed shared array takes no narrower store): vectorized on both sides of the
  transposition;
- else vectors along `minor`, fetched element by element.
`V = 0` where none spreads.
"""
function copy_shape(R, K, ::Type{Tg}, contiguous, minor, WG, sw) where {Tg}
    minor === contiguous && return (copy_width(R, K, Tg, minor, WG, sw), minor, 1)
    for V in unique((16 ÷ sizeof(Tg), 4))
        copy_divides(R, K, V, contiguous, WG; gather=sw) && return (V, contiguous, sw)
    end
    (copy_width(R, K, Tg, minor, WG, sw), minor, 1)
end

"""
    operand_copy(tile, op, Tg, destination; order) -> CopyPlan

The copy of a tile's operand `op` into the shared tile `destination` (elements of its (row,
K) coordinates, affine with one unit stride) by [`copy_shape`](@ref), walking the input's
contiguous dimension `order` first.
"""
function operand_copy(tile, op, ::Type{Tg}, destination; order) where {Tg}
    R = op === :A ? bm(tile) : bn(tile); K = bk(tile)
    V, vd, gather = copy_shape(R, K, Tg, order, first(shared_major(destination)), wgsize(tile), sharedwidth(tile))
    V == 0 && throw(UnsupportedPlan("the operand tile's copies do not spread over the workgroup"))
    CopyPlan(tile_copy_ownership(tile, op, V, vd; order, gather), operand_source((R,K)), destination,
        GlobalLoad(V; alignment_bytes=V * sizeof(Tg), bounds=copy_bounds(isexact(tile))))
end

"""
    global_read_offsets(copies, sw; wide) -> copies

The copies with their repetitions addressed by Tensile's rule for global read offsets: one
lane offset per copy and a uniform offset per repetition (Tensile's SGPR offsets from
GlobalReadOffset+0, Common.py 833-840) where [`uniform_read_offsets`](@ref) says so, else a
lane offset per repetition (its VGPR offsets). A repetition is one load where `wide` says
the copy reads whole vectors, else one per element. A copy whose threads disagree on a
repetition's delta has no uniform offsets and keeps lane offsets, as Tensile keeps VGPR
offsets where its pointer shift must move them (4597-4600).
"""
function global_read_offsets(copies::Tuple,sw;wide=map(c->true,copies))
    uniform=uniform_read_offsets(all(buffer_loads,copies),sum(map(copy_loads,copies,wide)))
    map(c->with_repetitions(c,uniform && uniform_repetitions(c,sw) ? UniformRepetitions() : LaneRepetitions()),copies)
end
copy_loads(copy,wide::Bool)=(repetitions=shape_size(layout_shape(copy.map.layout)[3]); wide ? repetitions : repetitions*copy_width(copy))
"""Tensile's `UseSgprForGRO` decision for a kernel issuing `loads` global loads per thread:
uniform offsets only with buffer loads, whose uniform offset operand takes them (without
buffer loads Tensile turns the option off, SolutionStructs.py 3316-3322), and then only
up to 35 loads (`UseSgprForGRO=-1`, 4642-4651)."""
uniform_read_offsets(buffer_loads::Bool,loads)=buffer_loads && loads<=35
"""Whether a copy reads its interior blocks, those of every K loop iteration, through buffer
loads. A [`GlobalLoad`](@ref) reads them through global loads on every backend: Vulkan's
physical storage buffer loads, ROCm's and CUDA's global loads. Only a guarded copy's edge
blocks go through `Shaders.bounded_load`, a buffer load where the device facts say
`buffer_loads`."""
buffer_loads(copy::CopyPlan)=buffer_loads(copy_load(copy))
buffer_loads(::GlobalLoad)=false
with_repetitions(copy,repetitions::RepetitionAddress)=CopyPlan(copy.map,copy.source,copy.destination,
    GlobalLoad(copy_width(copy);alignment_bytes=copy_alignment(copy),repetitions,bounds=copy_bounds(copy)),copy_store(copy))

struct UnsupportedPlan <: Exception
    reason::String
end
Base.showerror(io::IO,e::UnsupportedPlan)=print(io,"unsupported GEMM plan: ",e.reason)
