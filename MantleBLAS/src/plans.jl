# BLAS-specific static plans. Memory coordinates are scalar elements; cooperative
# fragments remain opaque unless an atom explicitly implements a mapped loader.
struct PipelinePlan{Buffers,Phases,OperandSlots,Prefetch} end
function PipelinePlan(; buffers=1, phases=1, operand_slots=phases, prefetch=false)
    buffers > 0 && phases > 0 && 0 < operand_slots <= phases ||
        throw(ArgumentError("invalid pipeline buffers, phases or operand slots"))
    PipelinePlan{buffers,phases,operand_slots,prefetch}()
end
pipeline_params(::PipelinePlan{B,P,S,F}) where {B,P,S,F} =
    (; buffers=B, phases=P, operand_slots=S, prefetch=F)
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
shared_allocation(::Tuple,cfg) = nothing
shared_allocation(arena::SharedArena,cfg) = quote
    sA=KI.localmemory($(smemtype(cfg)),Val(($(arena_elements(arena)÷sharedwidth(cfg)),)))
    sB=sA
end

struct GemmPlan{Config,A,B,Matrix,Pipeline,Traversal,Storage}
    copy_a::A
    copy_b::B
    matrix::Matrix
    pipeline::Pipeline
    traversal::Traversal
end
plan_config(::GemmPlan{C}) where C = C
plan_placement(::GemmPlan{C,A,B,M,P,T,S}) where {C,A,B,M,P,T,S} = S
plan_storage(plan) = storage_extents(plan_placement(plan))
plan_smem_len(plan,op) = plan_storage(plan)[op===:A ? 1 : 2]÷sharedwidth(plan_config(plan))
function GemmPlan(cfg::Type{<:Config}, a::CopyPlan, b::CopyPlan;
                  matrix=config_mma(cfg),
                  pipeline=PipelinePlan(buffers=params(cfg).ST,phases=params(cfg).KA,
                      prefetch=prefetch_staging(cfg)), traversal=TraversalPlan(group=params(cfg).G),
                  storage_elements=(smem_len(cfg,:A)*sharedwidth(cfg),smem_len(cfg,:B)*sharedwidth(cfg)))
    GemmPlan{cfg,typeof(a),typeof(b),typeof(matrix),typeof(pipeline),typeof(traversal),storage_elements}(
        a,b,matrix,pipeline,traversal)
end

"The tiled MMA of a configuration: its atom tiled in order, physical operands as logical."
config_mma(cfg) = (p = params(cfg);
    TiledMMA(MatrixAtom(p.AT); subgroups=(p.WM,p.WN), atoms=(p.STM,p.STN,p.KA)))

"""
    config_copy_ownership(cfg, op, V; order) -> LogicalMap

Who copies what of a configuration's operand `op` tile (R x K): blocks of `V` elements
along its shared vector dimension, numbered along `order` (`:r` or `:k`) first; pass `q`
of thread `t` copies block `t + q*WG`. That is Tensile's global read tile and unroll
assignment (KernelWriter.py 4509-4565) as CuTe's composition of the block walk with the
threads' and passes' layout; the composition coalesces the walk, so a pass need not cover
whole rows of blocks.
"""
function config_copy_ownership(cfg, op, V; order=vecdim(cfg,Val(op)))
    order in (:r,:k) || throw(ArgumentError("copy order must be :r or :k"))
    R = op === :A ? bm(cfg) : bn(cfg); K = bk(cfg); WG = wgsize(cfg)
    vd = vecdim(cfg,Val(op)); block = vd === :r ? (V,1) : (1,V)
    R % block[1] == 0 && K % block[2] == 0 || throw(ArgumentError("copy vectors do not divide the tile"))
    grid = (R ÷ block[1], K ÷ block[2])             # blocks along r and k
    step = (block[1], R * block[2])                  # a block's step in the column-major tile
    walk = order === :r ? Layout(grid, step) : Layout(reverse(grid), reverse(step))
    passes, left = divrem(prod(grid), WG)
    left == 0 || throw(ArgumentError("copy tile does not divide the workgroup"))
    tq = composition(walk, Layout((WG, passes), (1, WG)))
    repeats = passes == 1 ? Layout(1, 0) : layout_mode(tq, 2)
    LogicalMap(make_layout(layout_mode(tq, 1), Layout(V, vd === :r ? 1 : R), repeats), (R, K))
end

"""Build a copy ownership map independently of its source and shared memory maps: `width`
elements per thread and pass, by default 16 bytes where the tile's staging takes them."""
function operand_copy_plan(cfg, op, Tg; order=vecdim(cfg,Val(op)),
                           width=staginglegal(cfg,op,16÷sizeof(Tg)) ? 16÷sizeof(Tg) : sharedwidth(cfg))
    R = op === :A ? bm(cfg) : bn(cfg); K = bk(cfg)
    coverage=config_copy_ownership(cfg,op,width;order)
    source=operand_source((R,K))
    # The configuration's shared tile in elements; its vectors are the only stride-one mode.
    vectors=shared_layout(cfg,Val(op))
    count(==(1),layout_stride(affine_layout(vectors)))==1 || throw(UnsupportedPlan("shared rows one vector apart are no element layout"))
    destination=downcast(vectors,sharedwidth(cfg))
    CopyPlan(coverage,source,destination,GlobalLoad(width;alignment_bytes=16,bounds=copy_bounds(params(cfg).EXACT)))
end

"""
    config_launch_plan(cfg, Val(LA), Val(LB), Val(VA), Val(VB), Ta, Tb) -> GemmPlan

The plan a Config launch lowers: its canonical plan with each operand's copy walking the
operand's contiguous dimension (`LA`, `LB`) first, `16 ÷ sizeof(T)` elements per thread and
pass where the launch reads 16-byte vectors (`VA`, `VB`), one shared vector otherwise, as
CUTLASS's builders derive a copy's value layout from the operand's alignment. Derived once
per signature.
"""
@generated function config_launch_plan(::Type{C},::Val{LA},::Val{LB},::Val{VA},::Val{VB},::Type{Ta},::Type{Tb}) where {C<:Config,LA,LB,VA,VB,Ta,Tb}
    width(wide,T)=wide ? 16÷sizeof(T) : sharedwidth(C)
    copies=(operand_copy_plan(C,:A,Ta;order=LA,width=width(VA,Ta)),operand_copy_plan(C,:B,Tb;order=LB,width=width(VB,Tb)))
    GemmPlan(C,global_read_offsets(copies,sharedwidth(C);wide=(VA,VB))...)
end

"""A runnable plan for the existing matrix atom, with independently chosen copy ownership.
`input_types` determine global copy width, not shared storage or accumulator type.
"""
GemmPlan(cfg::Type{<:Config}; input_types=(Float16,Float16), copy_order=(:r,:k)) =
    GemmPlan(cfg,input_types...,Val(copy_order))
# The layout algebra derives the plan once per signature, when this method specializes;
# calls return it as a constant.
@generated GemmPlan(::Type{C},::Type{Ta},::Type{Tb},::Val{O}) where {C<:Config,Ta,Tb,O} =
    GemmPlan(C,global_read_offsets((operand_copy_plan(C,:A,Ta;order=O[1]),operand_copy_plan(C,:B,Tb;order=O[2])),sharedwidth(C))...)

"""
    global_read_offsets(copies, sw; wide) -> copies

The copies with their repetitions addressed by Tensile's rule for global read offsets: one
lane offset per copy and a uniform offset per repetition (Tensile's SGPR offsets from
GlobalReadOffset+0, Common.py 833-840) where [`uniform_read_offsets`](@ref) says so, else a
lane offset per repetition (its VGPR offsets). A repetition is one load where `wide` says
the copy reads whole vectors, else one per element. A copy whose threads disagree on a
repetition's delta (a swizzled destination) has no uniform offsets and keeps lane offsets,
as Tensile keeps VGPR offsets where its pointer shift must move them (4597-4600).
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
blocks go through `Shaders.bounded_load`, a buffer load on ROCm."""
buffer_loads(copy::CopyPlan)=buffer_loads(copy_load(copy))
buffer_loads(::GlobalLoad)=false
with_repetitions(copy,repetitions::RepetitionAddress)=CopyPlan(copy.map,copy.source,copy.destination,
    GlobalLoad(copy_width(copy);alignment_bytes=copy_alignment(copy),repetitions,bounds=copy_bounds(copy)),copy_store(copy))

struct UnsupportedPlan <: Exception
    reason::String
end
Base.showerror(io::IO,e::UnsupportedPlan)=print(io,"unsupported GEMM plan: ",e.reason)

"""Exact reference memory maps and matrix/pipeline requirements; not an approximation.

Recipes: K16 one buffer (rocBLAS solution 55), K32 one buffer (99) and K32 two
buffers (71). Defaults for tile order and K stagger follow the same solutions;
the two-buffer recipe places both buffers in Tensile's shared arena. `swizzled_b`
replaces shared B's padding by the narrowest swizzle under which its fragment row reads
and copy stores are free of bank conflicts ([`conflict_free_swizzle`](@ref))."""
reference_plan(; depth=32, buffers=1, group=buffers==2 ? 1 : 8,
               stagger=(depth,buffers)==(32,1) ? 32 : 0, exact=true, swizzled_b=false) =
    reference_plan(Val((depth,buffers,group,stagger,exact,swizzled_b)))
# The derivation, which the generated `reference_plan(::Val)` runs once per recipe.
function reference_plan(depth,buffers,group,stagger,exact,swizzled_b)
    depth in (16,32) || throw(ArgumentError("reference depth must be 16 or 32"))
    buffers==1 || (buffers,depth)==(2,32) ||
        throw(UnsupportedPlan("reference shared double buffering exists only for the K32 recipe"))
    buffers==1 || exact || throw(UnsupportedPlan("reference shared double buffering requires exact tiles"))
    cfg=Config{Coop,4,4,2,2,depth÷16,(0,1),exact,group,Int32,Pipeline{buffers,true,true}}
    base=GemmPlan(cfg)
    width=depth÷4
    # The tiled MMA computes C^T = B^T A^T. A subgroup interleaves its four fragments'
    # rows (tiled row c + 16f + 64w is row 4c + f + 64w) and pairs its columns (tiled
    # column c + 16f + 64w is column 2c + f%2 + 64(f÷2) + 32w).
    rows=Layout((16,4,2),(4,1,64)); columns=Layout((16,(2,2),2),(2,(1,64),32))
    mma=TiledMMA(MatrixAtom(Coop;transposed=true);subgroups=(2,2),atoms=(4,4,depth÷16),permutation=(rows,columns))
    # The copies: 128 threads in 32-lane subgroups, each copying `width` consecutive
    # elements along the operand's contiguous dimension (rows of A, K of B).
    subgroup=lanes(Coop)
    # A: lanes and subgroups take K columns 4 apart (K16), or 2 and 8 apart (K32); the
    # repetitions take the others: every thread copies the two K values of a pair in
    # consecutive repetitions, so it can store whole shared vectors of the paired A
    # layout below (K32; K16 stores them one element at a time, see its store atom).
    athreads=Layout(depth==16 ? (32,4) : (16,8))
    acopy=tiled_copy((128,depth==16 ? Layout(4,4) : Layout((2,4),(2,8))),athreads,Layout(width,1),subgroup_shape(athreads,subgroup))
    # B: a subgroup's lanes take a row's K vectors first, then 8 consecutive rows; the
    # subgroups take rows 32 apart and the repetitions the rows between.
    bthreads=Layout((32,4),(4,1))
    bcopy=tiled_copy((Layout((8,4),(1,32)),depth),bthreads,Layout(width,32),subgroup_shape(bthreads,subgroup))
    # A matrix fragment register holds two consecutive K values of one row. Shared A
    # keeps them together, so one 32-bit shared read fills a register: rocBLAS keeps A
    # row-contiguous and fills the halves with two 16-bit reads that complete in order
    # without a wait, but a compiler that tracks registers, not halves, waits between
    # them (LLVM on gfx1151: 32 waits per K16 step). Each fragment's 32 rows (row
    # 64w + 4c + f: wave w, lane c, fragment f) get their own block of 32·depth
    # elements, K pairs 64 apart inside it, so the reads of one fragment's registers
    # are the nearest ones to merge: element (r, k) at 32·depth·f + 2c + 32w + k%2 +
    # 64(k÷2). With row-adjacent fragments LLVM merged the four fragments' registers
    # into one 128-bit read per lane and moved them apart, spilling the K32 loop.
    # Rows in storage order (f, c, w) are the modes of the row permutation's inverse;
    # the storage order is (K pair half, c, w, K pair, f).
    shared_a=make_ordered_layout((layout_shape(right_inverse(rows)),(2,depth÷2)),((5,2,3),(1,4)))
    # Shared B holds rows of K; fragment rows are read 16 bytes at a time, rows 2
    # apart. Padding every 128 bytes by 16 bytes, or a swizzle, spreads them over the banks.
    rows_b=Layout((128,depth),(depth,1)); bownership=copy_ownership(bcopy,(128,depth))
    shared_b=swizzled_b ? composition(reference_b_swizzle(mma,shared_a,rows_b,bownership,width),rows_b) :
        compose_layout(BlockPad(64,8),rows_b)
    bounds=copy_bounds(exact)
    load=GlobalLoad(width;alignment_bytes=2width,bounds)
    # Shared memory, not registers, interleaves the K16 tile's A pairs: 16 single-element
    # stores replaced 12 v_mov_b16 and 5 stores per tile, +1.6% at 1024x1024x4096 and +1.9%
    # at 1024^3 on gfx1151, where the loop runs at the speed of its VALU work (16 extra
    # FMAs per tile cost 2.5%). K32 keeps the register pairs: its 32 element stores per
    # tile ran 1.2% below 24 moves and 7 stores at 4096x4096x256.
    a=CopyPlan(copy_ownership(acopy,(128,depth)),base.copy_a.source,shared_a,load,SharedStore(depth==16 ? 1 : nothing))
    b=CopyPlan(bownership,base.copy_b.source,shared_b,load)
    # Four 8- or 16-byte loads per operand, addressed by Tensile's rule: global loads take
    # a lane offset per repetition. (Uniform bases, which Tensile takes only for buffer
    # loads, saved 6 vector address operations per K16 tile, +0.7% at 1024x1024x4096 on
    # gfx1151, and moved eight address reloads into the K32 loop, within 0.3% at
    # 4096x4096x256.)
    a,b=global_read_offsets((a,b),sharedwidth(cfg))
    extents=(storage_extent(shared_a),storage_extent(shared_b))
    GemmPlan(cfg,a,b;matrix=mma,
        pipeline=PipelinePlan(buffers=buffers,phases=depth÷16,operand_slots=1,prefetch=exact),
        traversal=TraversalPlan(group=group,stagger=stagger,stagger_stride=stagger==0 ? 0 : 256),
        storage_elements=buffers==1 ? extents : pointer_swap_arena(extents))
end

"""The swizzle of reference shared B's rows: the narrowest under which a subgroup's
fragment row reads (16 bytes per row, rows in lane order) and the copy's stores are free
of bank conflicts."""
function reference_b_swizzle(mma,shared_a,rows,ownership,width)
    p=mma_params(mma)
    accesses(memory)=begin
        operand=operand_memory_layout(mma,:B,shared_a,memory)
        reads=[(2 .* [operand((r,8c,w,f,k)) for r in 0:15],16)
               for c in 0:1,w in 0:p.subgroups[2]-1,f in 0:p.atoms[2]-1,k in 0:p.atoms[3]-1]
        threads,values,repeats=map(shape_size,layout_shape(ownership.layout))
        writes=[(2 .* [memory(ownership(t,0,q)) for t in 0:threads-1],2width) for q in 0:repeats-1]
        [vec(reads);writes]
    end
    swizzle=conflict_free_swizzle(rows,8,accesses)
    swizzle===nothing && throw(UnsupportedPlan("no swizzle frees shared B's reads and writes of bank conflicts"))
    swizzle
end
