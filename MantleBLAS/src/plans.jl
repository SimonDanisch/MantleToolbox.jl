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

struct GemmPlan{Config,A,B,Matrix,Pipeline,Traversal,Storage}
    copy_a::A
    copy_b::B
    matrix::Matrix
    pipeline::Pipeline
    traversal::Traversal
end
plan_config(::GemmPlan{C}) where C = C
plan_storage(::GemmPlan{C,A,B,M,P,T,S}) where {C,A,B,M,P,T,S} = S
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

"Exact reference memory maps and matrix/pipeline requirements; not an approximation."
function reference_plan(; depth=32, buffers=1, group=8, stagger=depth==32 ? 32 : 0, exact=true)
    buffers==1 || throw(UnsupportedPlan("reference double-buffer placement requires explicit storage offsets"))
    depth in (16,32) || throw(ArgumentError("reference depth must be 16 or 32"))
    cfg=Config{Coop,4,4,2,2,depth÷16,(0,1),exact,group,Int32,Pipeline{buffers,true,true}}
    base=GemmPlan(cfg)
    width=depth÷4
    amap=depth==16 ? LogicalMap(Layout(((32,4),4,4),((4,512),1,128)),(128,16)) :
        LogicalMap(Layout((((16,2),4),8,4),(((8,128),1024),1,256)),(128,32))
    bmap=LogicalMap(Layout((((4,8),4),width,4),(((128*width,1),32),128,8)),(128,depth))
    shared_a=Layout((128,depth),(1,128))
    shared_b=compose_layout(BlockPad(64,8),Layout((128,depth),(depth,1)))
    a=CopyPlan(amap,base.copy_a.source,shared_a;width=width,alignment_bytes=2width)
    b=CopyPlan(bmap,base.copy_b.source,shared_b;width=width,alignment_bytes=2width)
    atom_a=LogicalMap(Layout((((16,2),(2,2)),16,4),(((4,0),(64,0)),128,1)),(128,16))
    atom_b=LogicalMap(Layout((((16,2),(2,2)),16,(2,2)),(((2,0),(0,32)),128,(1,64))),(128,16))
    atom_c=LogicalMap(Layout((((16,2),(2,2)),8,(4,(2,2))),
        (((4,256),(64,4096)),512,(1,(128,8192)))),(128,128))
    GemmPlan(cfg,a,b;matrix=MatrixPlan(Coop;replication=(4,4,depth÷16),orientation=:transpose_product,interleave=(4,2),ownership=(atom_a,atom_b,atom_c)),
        pipeline=PipelinePlan(buffers=buffers,phases=depth÷16,operand_slots=1,prefetch=exact),
        traversal=TraversalPlan(group=group,stagger=stagger,stagger_stride=stagger==0 ? 0 : 256),
        storage_elements=(128*depth,128*depth+8*(128*depth÷64)))
end
