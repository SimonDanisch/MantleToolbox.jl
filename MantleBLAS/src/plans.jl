# BLAS-specific static plans. Memory coordinates are scalar elements; cooperative
# fragments remain opaque unless an atom explicitly implements a mapped loader.
struct MatrixPlan{Atom,Replication,Orientation,Interleave,Ownership} end
MatrixPlan(atom; replication=(1,1,1), orientation=:normal, interleave=(1,1), ownership=(nothing,nothing,nothing)) =
    MatrixPlan{atom,replication,orientation,interleave,ownership}()

matrix_params(::MatrixPlan{A,R,O,I,M}) where {A,R,O,I,M} = (; atom=A, replication=R, orientation=O, interleave=I, ownership=M)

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
operand_index(op) = op===:A ? 1 : op===:B ? 2 : throw(ArgumentError("operand must be :A or :B"))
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
                  matrix=MatrixPlan(atomof(cfg);replication=(params(cfg).STM,params(cfg).STN,params(cfg).KA)),
                  pipeline=PipelinePlan(buffers=params(cfg).ST,phases=params(cfg).KA,
                      prefetch=prefetch_staging(cfg)), traversal=TraversalPlan(group=params(cfg).G),
                  storage_elements=(smem_len(cfg,:A)*sharedwidth(cfg),smem_len(cfg,:B)*sharedwidth(cfg)))
    GemmPlan{cfg,typeof(a),typeof(b),typeof(matrix),typeof(pipeline),typeof(traversal),storage_elements}(
        a,b,matrix,pipeline,traversal)
end

"Build a copy ownership map independently of its source and shared memory maps."
function operand_copy_plan(cfg, op, Tg; order=vecdim(cfg,Val(op)))
    order in (:r,:k) || throw(ArgumentError("copy order must be :r or :k"))
    R = op === :A ? bm(cfg) : bn(cfg); K = bk(cfg); WG=wgsize(cfg)
    V = staginglegal(cfg,op,16÷sizeof(Tg)) ? 16÷sizeof(Tg) : sharedwidth(cfg)
    vd=vecdim(cfg,Val(op)); nr,nk=vd===:r ? (R÷V,K) : (R,K÷V)
    rs,ks=vd===:r ? (V,R) : (1,R*V)
    fast,slow,fs,ss = order===:r ? (nr,nk,rs,ks) : (nk,nr,ks,rs)
    if WG <= fast
        fast % WG == 0 || throw(ArgumentError("copy thread factor does not divide the tile"))
        ts,td=WG,fs; reps=(fast÷WG,slow); rd=(WG*fs,ss)
    else
        WG % fast == 0 && slow % (WG÷fast) == 0 || throw(ArgumentError("copy tile does not divide the workgroup"))
        ts,td=(fast,WG÷fast),(fs,ss); reps=slow÷(WG÷fast); rd=(WG÷fast)*ss
    end
    coverage=LogicalMap(Layout((ts,V,reps),(td,vd===:r ? 1 : R,rd)),(R,K))
    source=Layout((R,K),(RuntimeStride{1}(),RuntimeStride{2}()))
    ld=smem_ld(cfg,op)*sharedwidth(cfg)
    destination=Layout((R,K),vd===:r ? (1,ld) : (ld,1))
    CopyPlan(coverage,source,destination;width=V,alignment_bytes=16)
end

"""A runnable plan for the existing matrix atom, with independently chosen copy ownership.
`input_types` determine global copy width, not shared storage or accumulator type.
"""
function GemmPlan(cfg::Type{<:Config}; input_types=(Float16,Float16), copy_order=(:r,:k))
    GemmPlan(cfg,operand_copy_plan(cfg,:A,input_types[1];order=copy_order[1]),
                 operand_copy_plan(cfg,:B,input_types[2];order=copy_order[2]))
end

struct UnsupportedPlan <: Exception
    reason::String
end
Base.showerror(io::IO,e::UnsupportedPlan)=print(io,"unsupported GEMM plan: ",e.reason)

"""Exact reference memory maps and matrix/pipeline requirements; not an approximation.

Recipes: K16 one buffer (rocBLAS solution 55), K32 one buffer (99) and K32 two
buffers (71). Defaults for tile order and K stagger follow the same solutions;
the two-buffer recipe places both buffers in Tensile's shared arena."""
function reference_plan(; depth=32, buffers=1, group=buffers==2 ? 1 : 8,
                        stagger=(depth,buffers)==(32,1) ? 32 : 0, exact=true)
    depth in (16,32) || throw(ArgumentError("reference depth must be 16 or 32"))
    buffers==1 || (buffers,depth)==(2,32) ||
        throw(UnsupportedPlan("reference shared double buffering exists only for the K32 recipe"))
    buffers==1 || exact || throw(UnsupportedPlan("reference shared double buffering requires exact tiles"))
    cfg=Config{Coop,4,4,2,2,depth÷16,(0,1),exact,group,Int32,Pipeline{buffers,true,true}}
    base=GemmPlan(cfg)
    width=depth÷4
    # Every thread copies the two K values of a pair in consecutive repetitions, so
    # it can store whole shared vectors of the paired A layout below (K32; K16 stores
    # them separately, see `stores`).
    amap=depth==16 ? LogicalMap(Layout(((32,4),4,4),((4,512),1,128)),(128,16)) :
        LogicalMap(Layout((((16,2),4),8,(2,2)),(((8,256),1024),1,(128,512))),(128,32))
    bmap=LogicalMap(Layout((((4,8),4),width,4),(((128*width,1),32),128,8)),(128,depth))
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
    shared_a=Layout(((4,16,2),(2,depth÷2)),((32depth,2,32),(1,64)))
    shared_b=compose_layout(BlockPad(64,8),Layout((128,depth),(depth,1)))
    # The K32 one-buffer recipe keeps per-repetition copy offsets: shared bases moved
    # eight address reloads into its loop on gfx1151 and ran within 0.3% of them at
    # 4096x4096x256. The K16 recipe shares one lane offset per operand among its four
    # copies, with each copy's delta in its own uniform base, as Tensile does: 2 instead
    # of 8 vector address operations per tile, +0.7% at 1024x1024x4096 on gfx1151.
    bases=buffers==2 || depth==16 ? :shared : :per_repetition
    # Shared memory, not registers, interleaves the K16 tile's A pairs: 16 single-element
    # stores replaced 12 v_mov_b16 and 5 stores per tile, +1.6% at 1024x1024x4096 and +1.9%
    # at 1024^3 on gfx1151, where the loop runs at the speed of its VALU work (16 extra
    # FMAs per tile cost 2.5%). K32 keeps the register pairs: its 32 element stores per
    # tile ran 1.2% below 24 moves and 7 stores at 4096x4096x256.
    stores=depth==16 ? :separate : :gathered
    a=CopyPlan(amap,base.copy_a.source,shared_a;width=width,alignment_bytes=2width,bases,stores)
    b=CopyPlan(bmap,base.copy_b.source,shared_b;width=width,alignment_bytes=2width,bases)
    atom_a=LogicalMap(Layout((((16,2),(2,2)),16,4),(((4,0),(64,0)),128,1)),(128,16))
    atom_b=LogicalMap(Layout((((16,2),(2,2)),16,(2,2)),(((2,0),(0,32)),128,(1,64))),(128,16))
    atom_c=LogicalMap(Layout((((16,2),(2,2)),8,(4,(2,2))),
        (((4,256),(64,4096)),512,(1,(128,8192)))),(128,128))
    extents=(128*depth,128*depth+8*(128*depth÷64))
    GemmPlan(cfg,a,b;matrix=MatrixPlan(Coop;replication=(4,4,depth÷16),orientation=:transpose_product,interleave=(4,2),ownership=(atom_a,atom_b,atom_c)),
        pipeline=PipelinePlan(buffers=buffers,phases=depth÷16,operand_slots=1,prefetch=exact),
        traversal=TraversalPlan(group=group,stagger=stagger,stagger_stride=stagger==0 ? 0 : 256),
        storage_elements=buffers==1 ? extents : pointer_swap_arena(extents))
end
