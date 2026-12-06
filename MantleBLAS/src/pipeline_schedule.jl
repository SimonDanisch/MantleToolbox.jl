# Generator-time pipeline operations. Operands are LOGICAL :A/:B throughout;
# matrix lowering owns physical operand orientation. These operations are not
# backend instructions, and a phase boundary is not a hardware barrier.
abstract type PipelineOperation end
struct ReadGlobal{Operand,Copy,Tile} <: PipelineOperation end
struct WriteShared{Operand,Copy,Buffer,Tile} <: PipelineOperation end
struct PublishShared{Buffer,Tile} <: PipelineOperation end
struct LoadOperand{Operand,Phase,Fragment,Slot,Buffer} <: PipelineOperation end
struct MatrixUpdate{Phase,Row,Column,Slot} <: PipelineOperation end
struct FinishOperandPhase{Phase,Slot} <: PipelineOperation end
struct ReleaseShared{Buffer} <: PipelineOperation end
# Performance ordering only: no memory visibility or thread rendezvous.
struct CompilerBoundary <: PipelineOperation end

struct PipelineSchedule{P,S,D}
    prologue::P
    steady::S
    drain::D
    phases::Int
    rows::Int
    columns::Int
    operand_slots::Int
    shared_buffers::Int
    copies_a::Int
    copies_b::Int
end

"""Known one-buffer, one-operand-slot schedules, expressed using logical operations.

Each phase loads complete operand fragments. The first phase interleaves next
tile copies with its matrix updates. The final phase releases shared storage
after its reads have completed across the entire workgroup, then overlaps its
last register-only updates with publication of the next tile.
"""
function reference_pipeline_schedule(;phases=2,rows=4,columns=4,copies_a=4,copies_b=4,compiler_order=true)
    phases in (1,2) && rows==4 && columns==4 || throw(UnsupportedPlan(
        "reference schedule requires one or two phases and four-by-four fragment replication"))
    copies_a>0 && copies_b>0 && copies_a+copies_b<=rows*columns ||
        throw(ArgumentError("global copies must fit the first phase's update slots"))
    reads=tuple((ReadGlobal{:A,i,0}() for i in 0:copies_a-1)...,
                (ReadGlobal{:B,i,0}() for i in 0:copies_b-1)...)
    writes=tuple((WriteShared{:A,i,0,0}() for i in 0:copies_a-1)...,
                 (WriteShared{:B,i,0,0}() for i in 0:copies_b-1)...)
    prologue=(reads...,writes...,PublishShared{0,0}())
    loads(phase)=tuple((LoadOperand{:A,phase,i,0,0}() for i in 0:rows-1)...,
                       (LoadOperand{:B,phase,j,0,0}() for j in 0:columns-1)...)
    updates(phase)=tuple((MatrixUpdate{phase,i,j,0}() for j in 0:columns-1 for i in 0:rows-1)...)
    nextreads=tuple((ReadGlobal{:A,i,1}() for i in 0:copies_a-1)...,
                    (ReadGlobal{:B,i,1}() for i in 0:copies_b-1)...)
    nextwrites=tuple((WriteShared{:A,i,0,1}() for i in 0:copies_a-1)...,
                     (WriteShared{:B,i,0,1}() for i in 0:copies_b-1)...)
    steady_ops=PipelineOperation[]
    drain_ops=PipelineOperation[]
    for phase in 0:phases-1
        append!(steady_ops,loads(phase))
        append!(drain_ops,loads(phase))
        phase_updates=updates(phase)
        for (q,update) in enumerate(phase_updates)
            phase==0 && q<=length(nextreads) && push!(steady_ops,nextreads[q])
            if phase==phases-1
                q==length(phase_updates)-1 && push!(steady_ops,ReleaseShared{0}())
                q==length(phase_updates) && append!(steady_ops,nextwrites)
            end
            push!(steady_ops,update)
        end
        push!(steady_ops,FinishOperandPhase{phase,0}())
        append!(drain_ops,phase_updates)
        push!(drain_ops,FinishOperandPhase{phase,0}())
    end
    push!(steady_ops,PublishShared{0,1}())
    schedule=PipelineSchedule(prologue,Tuple(steady_ops),Tuple(drain_ops),
        phases,rows,columns,1,1,copies_a,copies_b)
    validate_pipeline_schedule(schedule)
    compiler_order ? constrain_pipeline_cadence(schedule) : schedule
end

"Preserve copy/update and shared-reuse cadence using compiler-only IR operations."
function constrain_pipeline_cadence(schedule::PipelineSchedule)
    ops=PipelineOperation[]
    firstwrite=findfirst(x->x isa WriteShared,schedule.steady)
    lastwrite=findlast(x->x isa WriteShared,schedule.steady)
    for (i,op) in enumerate(schedule.steady)
        bracket=op isa Union{ReadGlobal,ReleaseShared}
        (bracket || i==firstwrite || op isa PublishShared) && push!(ops,CompilerBoundary())
        push!(ops,op)
        (bracket || i==lastwrite) && push!(ops,CompilerBoundary())
    end
    constrained=PipelineSchedule(schedule.prologue,Tuple(ops),schedule.drain,
        schedule.phases,schedule.rows,schedule.columns,schedule.operand_slots,
        schedule.shared_buffers,schedule.copies_a,schedule.copies_b)
    validate_pipeline_schedule(constrained)
    constrained
end

# This simulator is a generator-time proof, not GPU code or runtime state.
# Readiness covers every subgroup: ReleaseShared emits a workgroup rendezvous,
# and is legal only after all subgroup-local operand reads in the common program.
mutable struct PipelineProof
    global_live::Dict{Tuple{Symbol,Int},Int}
    pending::Dict{Int,Tuple{Int,Set{Tuple{Symbol,Int}}}}
    published::Dict{Int,Int}
    released::Set{Tuple{Int,Int}}
    fragments::Dict{Tuple{Symbol,Int,Int},Tuple{Int,Int}}
    reads::Set{Tuple{Int,Symbol,Int,Int}}
    products::Set{NTuple{4,Int}}
end
PipelineProof()=PipelineProof(Dict(),Dict(),Dict(),Set(),Dict(),Set(),Set())
_schedule_error(message)=throw(ArgumentError("invalid pipeline schedule: "*message))
_copy_count(s,op)=op===:A ? s.copies_a : op===:B ? s.copies_b : _schedule_error("unknown logical operand")
_fragment_count(s,op)=op===:A ? s.rows : op===:B ? s.columns : _schedule_error("unknown logical operand")
_valid_copy(s,op,i)=0<=i<_copy_count(s,op) || _schedule_error("copy index outside operand")
_valid_buffer(s,b)=0<=b<s.shared_buffers || _schedule_error("shared buffer index outside budget")
_valid_slot(s,slot)=0<=slot<s.operand_slots || _schedule_error("operand slot outside budget")

_prove_operation!(p,s,::CompilerBoundary,tile,next)=nothing

function _prove_operation!(p,s,::ReadGlobal{O,C,T},tile,next) where {O,C,T}
    _valid_copy(s,O,C)
    T in (0,1) && (T==0 || next) || _schedule_error("phantom next-tile fetch in drain")
    key=(O,C)
    haskey(p.global_live,key) && _schedule_error("global register slot overwritten before shared store consumed it")
    p.global_live[key]=tile+T
end
function _prove_operation!(p,s,::WriteShared{O,C,B,T},tile,next) where {O,C,B,T}
    _valid_copy(s,O,C); _valid_buffer(s,B)
    T in (0,1) && (T==0 || next) || _schedule_error("next-tile store in drain")
    target=tile+T
    get(p.global_live,(O,C),-1)==target || _schedule_error("shared store has no matching global value")
    if haskey(p.published,B)
        (B,p.published[B]) in p.released || _schedule_error("shared overwrite before all-subgroup release barrier")
    end
    oldtarget,done=get!(p.pending,B) do
        (target,Set{Tuple{Symbol,Int}}())
    end
    oldtarget==target || _schedule_error("shared stores from different tiles overlap")
    (O,C) in done && _schedule_error("duplicate shared store")
    push!(done,(O,C));delete!(p.global_live,(O,C))
end
function _prove_operation!(p,s,::PublishShared{B,T},tile,next) where {B,T}
    _valid_buffer(s,B)
    T in (0,1) && (T==0 || next) || _schedule_error("next-tile publish in drain")
    haskey(p.pending,B) || _schedule_error("publish without shared writes")
    target,done=p.pending[B]
    target==tile+T && length(done)==s.copies_a+s.copies_b || _schedule_error("incomplete shared publication")
    p.published[B]=target;delete!(p.pending,B)
end
function _prove_operation!(p,s,::LoadOperand{O,P,F,S,B},tile,next) where {O,P,F,S,B}
    _valid_slot(s,S);_valid_buffer(s,B)
    0<=P<s.phases && 0<=F<_fragment_count(s,O) || _schedule_error("fragment coordinate outside tile")
    get(p.published,B,-1)==tile || _schedule_error("operand read before matching tile publication")
    (B,tile) in p.released && _schedule_error("operand read after shared release")
    key=(O,S,F)
    haskey(p.fragments,key) && _schedule_error("operand register slot overwritten before last matrix consumer")
    read=(tile,O,P,F)
    read in p.reads && _schedule_error("duplicate operand read")
    p.fragments[key]=(tile,P);push!(p.reads,read)
end
function _prove_operation!(p,s,::MatrixUpdate{P,I,J,S},tile,next) where {P,I,J,S}
    _valid_slot(s,S)
    0<=P<s.phases && 0<=I<s.rows && 0<=J<s.columns || _schedule_error("matrix product outside tile")
    get(p.fragments,(:A,S,I),(-1,-1))==(tile,P) &&
        get(p.fragments,(:B,S,J),(-1,-1))==(tile,P) || _schedule_error("matrix update uses unavailable operand phase")
    product=(tile,P,I,J)
    product in p.products && _schedule_error("duplicate matrix product")
    push!(p.products,product)
end
function _prove_operation!(p,s,::FinishOperandPhase{P,S},tile,next) where {P,S}
    _valid_slot(s,S)
    all((tile,P,i,j) in p.products for j in 0:s.columns-1 for i in 0:s.rows-1) ||
        _schedule_error("operand slot released before all matrix products consumed it")
    for op in (:A,:B),i in 0:_fragment_count(s,op)-1
        key=(op,S,i)
        get(p.fragments,key,(-1,-1))==(tile,P) || _schedule_error("phase finish has no live operand slot")
        delete!(p.fragments,key)
    end
end
function _prove_operation!(p,s,::ReleaseShared{B},tile,next) where B
    _valid_buffer(s,B)
    get(p.published,B,-1)==tile || _schedule_error("release has no matching shared tile")
    all((tile,op,phase,i) in p.reads for op in (:A,:B) for phase in 0:s.phases-1 for i in 0:_fragment_count(s,op)-1) ||
        _schedule_error("shared release before all participating subgroup reads")
    (B,tile) in p.released && _schedule_error("duplicate shared release")
    push!(p.released,(B,tile))
end
function _prove_tile_complete(p,s,tile)
    all((tile,phase,i,j) in p.products for phase in 0:s.phases-1 for j in 0:s.columns-1 for i in 0:s.rows-1) ||
        _schedule_error("tile has missing matrix products")
    isempty(p.fragments) || _schedule_error("operand slots remain live at tile boundary")
    isempty(p.global_live) || _schedule_error("unconsumed global register values at tile boundary")
    isempty(p.pending) || _schedule_error("unpublished shared writes at tile boundary")
end

"Validate one-tile drain and repeated steady-state execution, including slot reuse."
function validate_pipeline_schedule(s::PipelineSchedule)
    all(>(0),(s.phases,s.rows,s.columns,s.operand_slots,s.shared_buffers,s.copies_a,s.copies_b)) ||
        _schedule_error("budgets and dimensions must be positive")
    for tiles in (1,3)
        p=PipelineProof()
        foreach(op->_prove_operation!(p,s,op,0,false),s.prologue)
        for tile in 0:tiles-1
            ops=tile==tiles-1 ? s.drain : s.steady
            foreach(op->_prove_operation!(p,s,op,tile,tile<tiles-1),ops)
            _prove_tile_complete(p,s,tile)
        end
    end
    true
end

# All callbacks below execute at GENERATION time. Returned GPU AST contains no
# callback closures. The matrix callback maps logical operand roles to physical
# atom roles; no native register ownership appears in the shared schedule.
emit_pipeline_operation(::CompilerBoundary,e)=:(KI.compiler_phase_boundary())
emit_pipeline_operation(::ReadGlobal{O,C,T},e) where {O,C,T}=e.read_global(O,C,T)
emit_pipeline_operation(::WriteShared{O,C,B,T},e) where {O,C,B,T}=e.write_shared(O,C,B,T)
emit_pipeline_operation(::LoadOperand{O,P,F,S,B},e) where {O,P,F,S,B}=e.load_operand(O,P,F,S,B)
emit_pipeline_operation(::MatrixUpdate{P,I,J,S},e) where {P,I,J,S}=e.matrix_update(P,I,J,S)
emit_pipeline_operation(::FinishOperandPhase{P,S},e) where {P,S}=e.phase_boundary(P,S)
emit_pipeline_operation(::PublishShared,e)=:(KI.barrier(KI.LOCAL_MEM_FENCE))
emit_pipeline_operation(::ReleaseShared,e)=:(KI.barrier(KI.LOCAL_MEM_FENCE))
emit_pipeline_operations(ops,e)=Expr(:block,(emit_pipeline_operation(op,e) for op in ops)...)

"""Lower an exact-tile pipeline into the existing kernel's `kstart`, `K`, `k0` scope.

The caller must select a qualified compiler phase-boundary implementation before
claiming a bounded operand-slot plan. This generator does not inspect disassembly
or convert scheduling hints into synchronization.
"""
function pipeline_body(schedule::PipelineSchedule,BK::Integer,I::Type{<:Integer},emitters)
    0<BK<=typemax(I) || throw(ArgumentError("pipeline K tile must fit the index type"))
    validate_pipeline_schedule(schedule)
    prologue=emit_pipeline_operations(schedule.prologue,emitters)
    steady=emit_pipeline_operations(schedule.steady,emitters)
    drain=emit_pipeline_operations(schedule.drain,emitters)
    quote
        k0=kstart
        if k0<K
            $prologue
            while k0+$I($BK)<K
                $steady
                k0+=$I($BK)
            end
            $drain
        end
    end
end
