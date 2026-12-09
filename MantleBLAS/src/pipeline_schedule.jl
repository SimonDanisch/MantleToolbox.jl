# Generator-time pipeline operations. Operands are LOGICAL :A/:B throughout;
# matrix lowering owns physical operand orientation. These operations are not
# backend instructions, and a phase boundary is not a hardware barrier.
#
# Shared buffer parameters are rotation-relative: in tile t, buffer B is the
# physical buffer mod(t+B, shared_buffers), so tile t's data lives in physical
# buffer mod(t, shared_buffers). With one shared buffer every index is 0.
# Tile parameters are relative too: a copy or publication in tile t for tile T
# concerns tile t+T, at most the pipeline distance ahead. Where t+T lies past
# the last tile the lowering skips it (`pipeline_body`).
abstract type PipelineOperation end
struct ReadGlobal{Operand,Copy,Tile} <: PipelineOperation end
struct WriteShared{Operand,Copy,Buffer,Tile} <: PipelineOperation end
struct PublishShared{Buffer,Tile} <: PipelineOperation end
struct LoadOperand{Operand,Phase,Fragment,Slot,Buffer} <: PipelineOperation end
struct MatrixUpdate{Phase,Row,Column,Slot} <: PipelineOperation end
struct FinishOperandPhase{Phase,Slot} <: PipelineOperation end
struct ReleaseShared{Buffer} <: PipelineOperation end
# One workgroup rendezvous carrying several shared effects, e.g. publishing the
# next tile's buffer while releasing the current one. A single effect is spelled
# as the PublishShared or ReleaseShared operation itself.
struct SharedRendezvous{Effects} <: PipelineOperation end
# Performance ordering only: no memory visibility or thread rendezvous.
struct CompilerBoundary <: PipelineOperation end

# Every function of an operation below runs at generation time and is compiled once for
# the operation's kind, not once per parameter combination: `@nospecialize` and the
# parameters read from the type at run time. Specializing them compiled a few hundred
# methods per tile shape (8 s for a 32-phase schedule, 2026-12-08).
"The type parameters of an operation, e.g. `(operand, copy, tile)` of a `ReadGlobal`."
operation_parameters(@nospecialize(op::PipelineOperation)) = Tuple(typeof(op).parameters)

SharedRendezvous(effects::Union{PublishShared,ReleaseShared}...)=
    (check_rendezvous(effects); SharedRendezvous{effects}())
shared_effect_buffer(@nospecialize(op::Union{PublishShared,ReleaseShared}))=first(operation_parameters(op))
# What each operation is, as methods rather than `isa` tests: the cadence and the
# rendezvous checks below ask these.
reads_global(@nospecialize(op::PipelineOperation)) = false
reads_global(@nospecialize(op::ReadGlobal)) = true
writes_shared(@nospecialize(op::PipelineOperation)) = false
writes_shared(@nospecialize(op::WriteShared)) = true
isboundary(@nospecialize(op::PipelineOperation)) = false
isboundary(::CompilerBoundary) = true
shared_effect(@nospecialize(op::Any)) = false
shared_effect(@nospecialize(op::Union{PublishShared,ReleaseShared})) = true
"A rendezvous's effects, as a vector: iterating their tuple compiles per combination."
rendezvous_effects(@nospecialize(op::SharedRendezvous)) = collect(PipelineOperation,only(operation_parameters(op)))

check_rendezvous(effects) =
    schedule_error("a rendezvous combines at least two publish or release effects")
function check_rendezvous(effects::Tuple)
    effects=collect(Any,effects)
    length(effects) >= 2 && all(shared_effect, effects) ||
        schedule_error("a rendezvous combines at least two publish or release effects")
    allunique(map(shared_effect_buffer,effects)) ||
        schedule_error("one rendezvous cannot apply two effects to the same shared buffer")
    true
end
releases_shared(@nospecialize(op::PipelineOperation)) = false
releases_shared(@nospecialize(op::ReleaseShared)) = true
releases_shared(@nospecialize(op::SharedRendezvous)) = any(releases_shared, rendezvous_effects(op))
publishes_shared(@nospecialize(op::PipelineOperation)) = false
publishes_shared(@nospecialize(op::PublishShared)) = true
publishes_shared(@nospecialize(op::SharedRendezvous)) = any(publishes_shared, rendezvous_effects(op))

"""
    PipelineSchedule(prologue, steady, drain, phases, rows, columns, operand_slots, shared_buffers, copies_a, copies_b)

A pipeline's operations: the `prologue` once, the `steady` state per tile, the `drain` for
the last tile. Each is a vector of the abstract `PipelineOperation`, so validating and
lowering a schedule compiles once, not once per tile shape: a tuple of the operations'
singleton types made every configuration's schedule a new type, and its validation and
lowering 2-12 s of compilation (2026-12-08).
"""
struct PipelineSchedule
    prologue::Vector{PipelineOperation}
    steady::Vector{PipelineOperation}
    drain::Vector{PipelineOperation}
    phases::Int
    rows::Int
    columns::Int
    operand_slots::Int
    shared_buffers::Int
    copies_a::Int
    copies_b::Int
    PipelineSchedule(prologue,steady,drain,dimensions::Integer...)=
        new(collect(PipelineOperation,prologue),collect(PipelineOperation,steady),collect(PipelineOperation,drain),dimensions...)
end

physical_buffer(buffers::Integer,tile::Integer,relative::Integer,I=Int)=mod(tile+relative,buffers)
# Runtime form for a physical tile buffer 0 <= tile < buffers: one uniform select.
physical_buffer(buffers::Integer,tile::Symbol,relative::Integer,I)=relative==0 ? tile :
    :(ifelse($tile>=$I($(buffers-relative)),$tile-$I($(buffers-relative)),$tile+$I($relative)))

# Logical operation families shared by every reference schedule.
struct ReferenceOperations
    phases::Int
    rows::Int
    columns::Int
    copies_a::Int
    copies_b::Int
end
# Vectors of the abstract operation type, built element by element: splatting the
# operations specializes the concatenation on every combination of their types.
operations(f,indices)=(ops=PipelineOperation[]; for i in indices; push!(ops,f(i)); end; ops)
global_reads(o::ReferenceOperations,tile)=
    [operations(i->ReadGlobal{:A,i,tile}(),0:o.copies_a-1);operations(i->ReadGlobal{:B,i,tile}(),0:o.copies_b-1)]
shared_writes(o::ReferenceOperations,buffer,tile)=
    [operations(i->WriteShared{:A,i,buffer,tile}(),0:o.copies_a-1);operations(i->WriteShared{:B,i,buffer,tile}(),0:o.copies_b-1)]
operand_loads(o::ReferenceOperations,phase,slot)=
    [operations(i->LoadOperand{:A,phase,i,slot,0}(),0:o.rows-1);operations(j->LoadOperand{:B,phase,j,slot,0}(),0:o.columns-1)]
matrix_updates(o::ReferenceOperations,phase,slot)=
    operations(((i,j),)->MatrixUpdate{phase,i,j,slot}(),((i,j) for j in 0:o.columns-1 for i in 0:o.rows-1))

"""One phase of a schedule whose phases each own an operand slot (slot = phase), its
loads interleaved with its products: every fragment of the held operand, then each
fragment of the `streamed` operand (`:A` or `:B`) followed by its products. Loading
every fragment first instead cost a 128x128 cooperative-matrix tile 24 VGPRs on gfx1151."""
function interleaved_phase(o::ReferenceOperations,phase,streamed)
    held,count=streamed===:B ? (:A,o.rows) : (:B,o.columns)
    ops=operations(f->LoadOperand{held,phase,f,phase,0}(),0:count-1)
    for f in 0:(streamed===:B ? o.columns : o.rows)-1
        push!(ops,LoadOperand{streamed,phase,f,phase,0}())
        for g in 0:count-1
            push!(ops,streamed===:B ? MatrixUpdate{phase,g,f,phase}() : MatrixUpdate{phase,f,g,phase}())
        end
    end
    push!(ops,FinishOperandPhase{phase,phase}())
    ops
end
interleaved_multiply(o::ReferenceOperations,streamed)=
    reduce(vcat,(interleaved_phase(o,phase,streamed) for phase in 0:o.phases-1);init=PipelineOperation[])
check_streamed(streamed)=streamed in (:A,:B) || throw(ArgumentError("the streamed operand must be :A or :B"))

"""
    whole_tile_schedule(; phases, rows, columns, copies_a, copies_b, streamed = :B)

The schedule without register prefetch, Tensile's `PrefetchGlobalRead=0` (KernelWriter.py
2518-2547: global read, local write, sync, local read and MACs in one iteration): each tile
copies its own operands into the one shared buffer, publishes it, multiplies it phase by
phase ([`interleaved_phase`](@ref)) and releases it. Its pipeline distance is 0, so it has
no prologue and its drain is its steady state: the lowering runs every tile alike. Copies
and products are separated by rendezvous, so no copy cadence is constrained.
"""
function whole_tile_schedule(;phases=1,rows=1,columns=1,copies_a=1,copies_b=1,streamed=:B)
    phases>0 && rows>0 && columns>0 || throw(ArgumentError("phases and fragment counts must be positive"))
    copies_a>0 && copies_b>0 || throw(ArgumentError("global copies must be positive"))
    check_streamed(streamed)
    o=ReferenceOperations(phases,rows,columns,copies_a,copies_b)
    steady=[global_reads(o,0);shared_writes(o,0,0);PipelineOperation[PublishShared{0,0}()];
        interleaved_multiply(o,streamed);PipelineOperation[ReleaseShared{0}()]]
    schedule=PipelineSchedule((),steady,steady,phases,rows,columns,phases,1,copies_a,copies_b)
    validate_pipeline_schedule(schedule)
    schedule
end

"""
    register_ahead_schedule(; phases, rows, columns, copies_a, copies_b, streamed = :B)

Two shared buffers fed through registers two tiles ahead, Tensile's `PrefetchGlobalRead=2`
with two LDS buffers ("do another prefetch while writing data from vgpr to lds",
Common.py 602-606): each tile first stores the next tile, fetched a tile earlier, into the
buffer the previous rendezvous released, then fetches the tile after it, multiplies its own
and synchronises once, publishing the next tile and releasing its own. The prologue stores
tile 0 and fetches tile 1 (KernelWriter.py 3090-3150); the tile before the last stores
without fetching (Tensile's NoGlobalLoadLoop) and the last only multiplies (its NoLoadLoop).
"""
function register_ahead_schedule(;phases=1,rows=1,columns=1,copies_a=1,copies_b=1,streamed=:B)
    phases>0 && rows>0 && columns>0 || throw(ArgumentError("phases and fragment counts must be positive"))
    copies_a>0 && copies_b>0 || throw(ArgumentError("global copies must be positive"))
    check_streamed(streamed)
    o=ReferenceOperations(phases,rows,columns,copies_a,copies_b)
    multiply=interleaved_multiply(o,streamed)
    prologue=[global_reads(o,0);shared_writes(o,0,0);global_reads(o,1);PipelineOperation[PublishShared{0,0}()]]
    steady=[shared_writes(o,1,1);global_reads(o,2);multiply;
        PipelineOperation[SharedRendezvous(PublishShared{1,1}(),ReleaseShared{0}())]]
    schedule=PipelineSchedule(prologue,steady,multiply,phases,rows,columns,phases,2,copies_a,copies_b)
    validate_pipeline_schedule(schedule)
    schedule
end

"""Known reference schedules with register prefetch, expressed using logical operations,
for `rows` A and `columns` B fragments per subgroup and `phases` K steps per tile, the
operand fragments of phase `p` in slot `p % operand_slots`; the drain issues no next-tile copy.

One operand slot: every phase loads complete operand fragments into the same slot, after
the previous phase's matrix updates (Tensile clamps PrefetchLocalRead to LoopIters-1); a
compiler phase boundary keeps the loads there where the device has a scheduling barrier,
elsewhere the order is the device compiler's to keep. Two or more slots: Tensile's
double-buffered local read
(PrefetchLocalRead=1, min(PLR+1, LoopIters) operand buffers, Common.py 608-636): phase 0's
operands load first, then each phase loads the next phase's operands into the next slot
before its own matrix updates, so no phase reuses a slot an unfinished phase holds and the
order needs no barrier (the MLIR pipeliner likewise expresses stages by the order of a
peeled prologue, kernel and epilogue alone, LoopPipelining.cpp 76-94).

One shared buffer follows Tensile ScheduleIterAlg 3 (solutions 55 and 99): the
first phase interleaves next tile copies with its matrix updates, one before each
update from the first (GlobalReadPerMfma=1), evenly more where the copies outnumber
the phase's updates. The final phase releases shared storage after its reads have
completed across the entire workgroup, then overlaps its last register-only updates
with the next tile's shared writes and publication.

A ring of `buffers` >= 2 rotating shared buffers follows ScheduleIterAlg 1
(solution 71, two buffers) for the tile `buffers-1` ahead, the tile CUTLASS's
multistage mainloop copies while it multiplies tile t (MainloopSm80CpAsync,
sm80_mma_multistage.hpp 280-343). The prologue fills every buffer but one, tiles
0 to buffers-2. In each tile the first phase issues `loads_before_copies` operand
loads, every global copy of tile t+buffers-1 and its remaining loads; each phase
then issues its share of that tile's shared writes and its matrix updates. One
rendezvous per tile publishes that tile's buffer and releases the current one,
which the next tile's copies fill. Without an asynchronous copy the copies stage
through registers, so a tile's shared writes follow its global reads within the
tile; the buffers between hold tiles t+1 to t+buffers-2, already published.
"""
function reference_pipeline_schedule(;phases=2,buffers=1,rows=4,columns=4,copies_a=4,copies_b=4,operand_slots=1,
                                     compiler_order=true,kwargs...)
    phases>0 && rows>0 && columns>0 || throw(ArgumentError("phases and fragment counts must be positive"))
    buffers>0 || throw(ArgumentError("shared buffers must be positive"))
    copies_a>0 && copies_b>0 || throw(ArgumentError("global copies must be positive"))
    0<operand_slots<=phases || throw(ArgumentError("operand slots must lie between one and the phases"))
    o=ReferenceOperations(phases,rows,columns,copies_a,copies_b)
    prologue=reference_prologue(o,buffers)
    drain=PipelineOperation[]
    for phase in 0:phases-1
        append!(drain,phase_loads(o,phase,operand_slots))
        append!(drain,matrix_updates(o,phase,phase%operand_slots))
        push!(drain,FinishOperandPhase{phase,phase%operand_slots}())
    end
    schedule=PipelineSchedule(prologue,reference_steady(Val(buffers),o,operand_slots;kwargs...),drain,
        phases,rows,columns,operand_slots,buffers,copies_a,copies_b)
    validate_pipeline_schedule(schedule)
    compiler_order ? constrain_pipeline_cadence(schedule) : schedule
end

# Every buffer but the one the first steady tile writes, as CUTLASS starts the copies
# of all pipes but the last: tile s into relative buffer s, each tile's shared writes
# before the next tile's copies reuse their registers, then one publication.
function reference_prologue(o::ReferenceOperations,buffers)
    filled=max(buffers-1,1)
    ops=PipelineOperation[]
    for tile in 0:filled-1
        append!(ops,global_reads(o,tile))
        append!(ops,shared_writes(o,tile,tile))
    end
    published=Tuple(PublishShared{tile,tile}() for tile in 0:filled-1)
    push!(ops,filled==1 ? only(published) : SharedRendezvous(published...))
    ops
end

"""The operand loads a phase issues before its matrix updates: with one slot its own, with
more the next phase's into the next slot, and phase 0 also its own first."""
function phase_loads(o::ReferenceOperations,phase,slots)
    slots==1 && return operand_loads(o,phase,0)
    ops=phase==0 ? operand_loads(o,0,0) : PipelineOperation[]
    phase+1<o.phases && append!(ops,operand_loads(o,phase+1,(phase+1)%slots))
    ops
end

function reference_steady(::Val{1},o::ReferenceOperations,slots)
    nextreads=global_reads(o,1)
    nextwrites=shared_writes(o,0,1)
    updates=o.rows*o.columns
    per=cld(length(nextreads),updates)
    ops=PipelineOperation[]
    for phase in 0:o.phases-1
        append!(ops,phase_loads(o,phase,slots))
        for (q,update) in enumerate(matrix_updates(o,phase,phase%slots))
            phase==0 && append!(ops,nextreads[min((q-1)*per+1,end+1):min(q*per,end)])
            if phase==o.phases-1
                q==max(updates-1,1) && push!(ops,ReleaseShared{0}())
                q==updates && append!(ops,nextwrites)
            end
            push!(ops,update)
        end
        push!(ops,FinishOperandPhase{phase,phase%slots}())
    end
    push!(ops,PublishShared{0,1}())
    ops
end

# Tensile KernelWriter.py: makeSubIterSchedule (949–985) issues half of an
# iteration's local reads, its global reads, the remaining reads, then its local
# writes before the math. makeSchedule front-loads every global read into
# iteration 0 (625–640) and gives local writes one per iteration from
# max(0, iterations-writes), all remaining ones in the last iteration (790–806).
# An operand load here is a whole fragment, so the read split is the number of
# fragments issued before the copies: solution 71 issues 36 of its 72 LDS reads,
# two whole A fragments and four scalar reads of a third (kernel-512.asm 359–398).
# A ring of N buffers copies tile t+N-1 where solution 71's two copy tile t+1.
function reference_steady(::Val{N},o::ReferenceOperations,slots;loads_before_copies=2) where N
    # A keyword call reaches this method for one buffer too: Val{1}'s takes no keywords.
    N>=2 || throw(ArgumentError("a single shared buffer has no operand loads before copies"))
    ahead=N-1
    nextwrites=shared_writes(o,ahead,ahead)
    writes=length(nextwrites); first_write_phase=max(0,o.phases-writes); written=0
    ops=PipelineOperation[]
    for phase in 0:o.phases-1
        loads=phase_loads(o,phase,slots)
        0<=loads_before_copies<=length(loads) || phase>0 ||
            throw(ArgumentError("operand loads before copies must lie within the first phase's loads"))
        if phase==0
            append!(ops,loads[1:loads_before_copies])
            append!(ops,global_reads(o,ahead))
            append!(ops,loads[loads_before_copies+1:end])
        else
            append!(ops,loads)
        end
        share=phase<first_write_phase ? 0 : phase<o.phases-1 ? 1 : writes-written
        append!(ops,nextwrites[written+1:written+share])
        written+=share
        append!(ops,matrix_updates(o,phase,phase%slots))
        push!(ops,FinishOperandPhase{phase,phase%slots}())
    end
    push!(ops,SharedRendezvous(PublishShared{ahead,ahead}(),ReleaseShared{0}()))
    ops
end

"""
    pipeliner_schedule(; buffers, phases, rows, columns, copies_a, copies_b, operand_slots = 1)

The MLIR software pipeliner's schedule of a K loop one tile deep, as IREE drives it
(Common/GPU/GPUPipelining.cpp: `setPipeliningMarkers` 202-256 puts the global loads, and
for store stage 0 the shared stores, in stage 0; `getPipelineStages` 125-157 puts every
other operation in the last stage and lists the stages in decreasing order; the pipeliner,
LoopPipelining.cpp, peels the prologue and the epilogue). Each tile multiplies first, phase
by phase with the operand loads of [`phase_loads`](@ref), and then copies the tile ahead:
- `buffers` 2 or more (store stage 0, `GPUMultiBuffering` depth + 1 buffers): the global
  loads and shared stores of tile t+buffers-1 into the buffer after the current one, and
  one rendezvous publishing it and releasing the current one (the barrier the pipeliner
  keeps of the two around the copy, 250-253). The prologue fills the buffers ahead;
- one buffer (store stage 1): the shared stores of the tile the previous one loaded into
  registers, its publication, the products, the global loads of the next tile and the
  release of the buffer. The prologue loads tile 0.
No compiler boundary holds the order: IREE places none.
"""
function pipeliner_schedule(;buffers=1,phases=2,rows=4,columns=4,copies_a=4,copies_b=4,operand_slots=1)
    phases>0 && rows>0 && columns>0 || throw(ArgumentError("phases and fragment counts must be positive"))
    buffers>0 || throw(ArgumentError("shared buffers must be positive"))
    copies_a>0 && copies_b>0 || throw(ArgumentError("global copies must be positive"))
    0<operand_slots<=phases || throw(ArgumentError("operand slots must lie between one and the phases"))
    o=ReferenceOperations(phases,rows,columns,copies_a,copies_b)
    multiply=PipelineOperation[]
    for phase in 0:phases-1
        append!(multiply,phase_loads(o,phase,operand_slots))
        append!(multiply,matrix_updates(o,phase,phase%operand_slots))
        push!(multiply,FinishOperandPhase{phase,phase%operand_slots}())
    end
    schedule=if buffers==1
        current=[shared_writes(o,0,0);PipelineOperation[PublishShared{0,0}()]]
        PipelineSchedule(global_reads(o,0),[current;multiply;global_reads(o,1);PipelineOperation[ReleaseShared{0}()]],
            [current;multiply],phases,rows,columns,operand_slots,buffers,copies_a,copies_b)
    else
        ahead=buffers-1
        steady=[multiply;global_reads(o,ahead);shared_writes(o,ahead,ahead);
            PipelineOperation[SharedRendezvous(PublishShared{ahead,ahead}(),ReleaseShared{0}())]]
        PipelineSchedule(reference_prologue(o,buffers),steady,multiply,phases,rows,columns,operand_slots,buffers,copies_a,copies_b)
    end
    validate_pipeline_schedule(schedule)
    schedule
end

"""Preserve copy/update and shared-reuse cadence using compiler-only IR operations.

Every maximal run of global copies, every maximal run of shared writes and every
rendezvous that releases shared storage is enclosed by compiler boundaries, so
copies keep their place among the matrix updates; publication is preceded by a
boundary. A run of copies stays one region: the backend issues it as one memory
clause with its address arithmetic ahead of it. A boundary between the copies of
a run split the clause and left each copy's address arithmetic between matrix
updates; with two copies before each of the first six updates of a four-phase
K64 tile that cost 2.5% (16.36 vs 16.77 TFLOPS at 512^3 on gfx1151).
"""
function constrain_pipeline_cadence(schedule::PipelineSchedule)
    ops=PipelineOperation[]
    boundary!()=(isempty(ops) || !isboundary(last(ops))) && push!(ops,CompilerBoundary())
    steady=schedule.steady
    copy(i)=1<=i<=length(steady) && reads_global(steady[i])
    shared_write(i)=1<=i<=length(steady) && writes_shared(steady[i])
    for (i,op) in enumerate(steady)
        release=releases_shared(op)
        (release || (copy(i) && !copy(i-1)) || (shared_write(i) && !shared_write(i-1)) || publishes_shared(op)) && boundary!()
        push!(ops,op)
        (release || (copy(i) && !copy(i+1)) || (shared_write(i) && !shared_write(i+1))) && boundary!()
    end
    constrained=PipelineSchedule(schedule.prologue,ops,schedule.drain,
        schedule.phases,schedule.rows,schedule.columns,schedule.operand_slots,
        schedule.shared_buffers,schedule.copies_a,schedule.copies_b)
    validate_pipeline_schedule(constrained)
    constrained
end

# This simulator is a generator-time proof, not GPU code or runtime state.
# Readiness covers every subgroup: ReleaseShared emits a workgroup rendezvous,
# and is legal only after all subgroup-local operand reads in the common program.
# Shared state is keyed by PHYSICAL buffer.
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
schedule_error(message)=throw(ArgumentError("invalid pipeline schedule: "*message))
copy_count(s,op)=op===:A ? s.copies_a : op===:B ? s.copies_b : schedule_error("unknown logical operand")
fragment_count(s,op)=op===:A ? s.rows : op===:B ? s.columns : schedule_error("unknown logical operand")
check_copy(s,op,i)=0<=i<copy_count(s,op) || schedule_error("copy index outside operand")
check_buffer(s,b)=0<=b<s.shared_buffers || schedule_error("shared buffer index outside budget")
check_slot(s,slot)=0<=slot<s.operand_slots || schedule_error("operand slot outside budget")

prove_operation!(p,s,::CompilerBoundary,tile,at)=nothing

# `at.later` tiles follow tile `tile`. A copy or publication for a tile past the last
# is skipped where the lowering guards it (prologue and steady state); the drain is
# not guarded, so it names only its own tile.
function skipped(T,at,message)
    T isa Int && T>=0 || schedule_error("tile offsets must be non-negative integers")
    T<=at.later && return false
    at.guarded || schedule_error(message)
    true
end

function prove_operation!(p,s,@nospecialize(op::ReadGlobal),tile,at)
    O,C,T=operation_parameters(op)
    check_copy(s,O,C)
    skipped(T,at,"phantom next-tile fetch in drain") && return
    key=(O,C)
    haskey(p.global_live,key) && schedule_error("global register slot overwritten before shared store consumed it")
    p.global_live[key]=tile+T
end
function prove_operation!(p,s,@nospecialize(op::WriteShared),tile,at)
    O,C,B,T=operation_parameters(op)
    check_copy(s,O,C); check_buffer(s,B)
    skipped(T,at,"next-tile store in drain") && return
    target=tile+T; buffer=physical_buffer(s.shared_buffers,tile,B)
    get(p.global_live,(O,C),-1)==target || schedule_error("shared store has no matching global value")
    if haskey(p.published,buffer)
        (buffer,p.published[buffer]) in p.released || schedule_error("shared overwrite before all-subgroup release barrier")
    end
    oldtarget,done=get!(p.pending,buffer) do
        (target,Set{Tuple{Symbol,Int}}())
    end
    oldtarget==target || schedule_error("shared stores from different tiles overlap")
    (O,C) in done && schedule_error("duplicate shared store")
    push!(done,(O,C));delete!(p.global_live,(O,C))
end
function prove_operation!(p,s,@nospecialize(op::PublishShared),tile,at)
    B,T=operation_parameters(op)
    check_buffer(s,B)
    skipped(T,at,"next-tile publish in drain") && return
    buffer=physical_buffer(s.shared_buffers,tile,B)
    haskey(p.pending,buffer) || schedule_error("publish without shared writes")
    target,done=p.pending[buffer]
    target==tile+T && length(done)==s.copies_a+s.copies_b || schedule_error("incomplete shared publication")
    p.published[buffer]=target;delete!(p.pending,buffer)
end
function prove_operation!(p,s,@nospecialize(op::LoadOperand),tile,at)
    O,P,F,S,B=operation_parameters(op)
    check_slot(s,S);check_buffer(s,B)
    0<=P<s.phases && 0<=F<fragment_count(s,O) || schedule_error("fragment coordinate outside tile")
    buffer=physical_buffer(s.shared_buffers,tile,B)
    get(p.published,buffer,-1)==tile || schedule_error("operand read before matching tile publication")
    (buffer,tile) in p.released && schedule_error("operand read after shared release")
    key=(O,S,F)
    haskey(p.fragments,key) && schedule_error("operand register slot overwritten before last matrix consumer")
    read=(tile,O,P,F)
    read in p.reads && schedule_error("duplicate operand read")
    p.fragments[key]=(tile,P);push!(p.reads,read)
end
function prove_operation!(p,s,@nospecialize(op::MatrixUpdate),tile,at)
    P,I,J,S=operation_parameters(op)
    check_slot(s,S)
    0<=P<s.phases && 0<=I<s.rows && 0<=J<s.columns || schedule_error("matrix product outside tile")
    get(p.fragments,(:A,S,I),(-1,-1))==(tile,P) &&
        get(p.fragments,(:B,S,J),(-1,-1))==(tile,P) || schedule_error("matrix update uses unavailable operand phase")
    product=(tile,P,I,J)
    product in p.products && schedule_error("duplicate matrix product")
    push!(p.products,product)
end
function prove_operation!(p,s,@nospecialize(op::FinishOperandPhase),tile,at)
    P,S=operation_parameters(op)
    check_slot(s,S)
    all((tile,P,i,j) in p.products for j in 0:s.columns-1 for i in 0:s.rows-1) ||
        schedule_error("operand slot released before all matrix products consumed it")
    for op in (:A,:B),i in 0:fragment_count(s,op)-1
        key=(op,S,i)
        get(p.fragments,key,(-1,-1))==(tile,P) || schedule_error("phase finish has no live operand slot")
        delete!(p.fragments,key)
    end
end
function prove_operation!(p,s,@nospecialize(op::ReleaseShared),tile,at)
    B=only(operation_parameters(op))
    check_buffer(s,B)
    buffer=physical_buffer(s.shared_buffers,tile,B)
    get(p.published,buffer,-1)==tile || schedule_error("release has no matching shared tile")
    all((tile,op,phase,i) in p.reads for op in (:A,:B) for phase in 0:s.phases-1 for i in 0:fragment_count(s,op)-1) ||
        schedule_error("shared release before all participating subgroup reads")
    (buffer,tile) in p.released && schedule_error("duplicate shared release")
    push!(p.released,(buffer,tile))
end
function prove_operation!(p,s,@nospecialize(op::SharedRendezvous),tile,at)
    check_rendezvous(only(operation_parameters(op)))
    for effect in rendezvous_effects(op)
        prove_operation!(p,s,effect,tile,at)
    end
end
# Register values may outlive their tile only for a later one: a schedule that fetches
# further ahead than it stores (Tensile's PrefetchGlobalRead=2) carries them across.
function prove_tile_complete(p,s,tile)
    all((tile,phase,i,j) in p.products for phase in 0:s.phases-1 for j in 0:s.columns-1 for i in 0:s.rows-1) ||
        schedule_error("tile has missing matrix products")
    isempty(p.fragments) || schedule_error("operand slots remain live at tile boundary")
    all(>(tile),values(p.global_live)) || schedule_error("unconsumed global register values at tile boundary")
    isempty(p.pending) || schedule_error("unpublished shared writes at tile boundary")
end

"""Validate one-tile drain and repeated steady-state execution, including slot reuse.

Tile counts cover two full rotations of the shared buffers, so the drain runs
from every physical buffer after every steady predecessor, and every count of
tiles from one up, so prologue and steady copies past the last tile are skipped
as the lowering skips them. A schedule of pipeline distance 0 copies only its own
tile, so its lowering runs every tile through the steady state: its drain must be it."""
function validate_pipeline_schedule(s::PipelineSchedule)
    all(>(0),(s.phases,s.rows,s.columns,s.operand_slots,s.shared_buffers,s.copies_a,s.copies_b)) ||
        schedule_error("budgets and dimensions must be positive")
    pipeline_distance(s)==0 && !(isempty(s.prologue) && s.drain==s.steady) &&
        schedule_error("a schedule without register prefetch has no prologue and drains through its steady state")
    for tiles in 1:2*s.shared_buffers+1
        p=PipelineProof()
        for op in s.prologue
            prove_operation!(p,s,op,0,(;later=tiles-1,guarded=true))
        end
        for tile in 0:tiles-1
            drain=tile==tiles-1
            at=(;later=tiles-1-tile,guarded=!drain)
            for op in (drain ? s.drain : s.steady)
                prove_operation!(p,s,op,tile,at)
            end
            prove_tile_complete(p,s,tile)
        end
        isempty(p.global_live) || schedule_error("global register values outlive the last tile")
    end
    true
end

# All callbacks below execute at GENERATION time. Returned GPU AST contains no
# callback closures. The matrix callback maps logical operand roles to physical
# atom roles; no native register ownership appears in the shared schedule.
# `buffer` maps a rotation-relative buffer to the physical one.
emit_pipeline_operation(::CompilerBoundary,@nospecialize(e),@nospecialize(buffer))=:(Shaders.compiler_phase_boundary())
emit_pipeline_operation(@nospecialize(op::ReadGlobal),@nospecialize(e),@nospecialize(buffer))=e.read_global(operation_parameters(op)...)
function emit_pipeline_operation(@nospecialize(op::WriteShared),@nospecialize(e),@nospecialize(buffer))
    O,C,B,T=operation_parameters(op)
    e.write_shared(O,C,buffer(B),T)
end
function emit_pipeline_operation(@nospecialize(op::LoadOperand),@nospecialize(e),@nospecialize(buffer))
    O,P,F,S,B=operation_parameters(op)
    e.load_operand(O,P,F,S,buffer(B))
end
emit_pipeline_operation(@nospecialize(op::MatrixUpdate),@nospecialize(e),@nospecialize(buffer))=e.matrix_update(operation_parameters(op)...)
emit_pipeline_operation(@nospecialize(op::FinishOperandPhase),@nospecialize(e),@nospecialize(buffer))=e.phase_boundary(operation_parameters(op)...)
emit_pipeline_operation(@nospecialize(op::Union{PublishShared,ReleaseShared,SharedRendezvous}),@nospecialize(e),@nospecialize(buffer))=
    :(KI.barrier(KI.LOCAL_MEM_FENCE))
emit_pipeline_operations(ops,@nospecialize(e),@nospecialize(buffer))=Expr(:block,Any[emit_pipeline_operation(op,e,buffer) for op in ops]...)

# How far ahead an operation's tile lies; only copies and publications name one.
tile_offset(@nospecialize(op::PipelineOperation))=0
tile_offset(@nospecialize(op::Union{ReadGlobal,WriteShared,PublishShared}))=last(operation_parameters(op))
tile_offset(@nospecialize(op::SharedRendezvous))=maximum(tile_offset,rendezvous_effects(op))
"The farthest tile ahead the steady state copies: 0 where each tile copies only its own."
pipeline_distance(s::PipelineSchedule)=maximum(tile_offset,s.steady;init=0)
# Copies for a later tile, which a guarded lowering skips past the last tile.
# Publications are not guarded: their rendezvous is a workgroup barrier.
copy_offset(@nospecialize(op::PipelineOperation))=0
copy_offset(@nospecialize(op::Union{ReadGlobal,WriteShared}))=tile_offset(op)

"""Lower `ops` with each run of copies for one later tile T inside a uniform
`if guard(T)`, so the copies of a tile past the last one are skipped. A guard known
at generation time is `true` (the tile exists: no branch) or `false` (it does not:
the copies are left out)."""
function emit_guarded_operations(ops,@nospecialize(e),@nospecialize(buffer),@nospecialize(guard))
    lowered=Any[]
    i=firstindex(ops)
    while i<=lastindex(ops)
        T=copy_offset(ops[i]); j=i
        while T>0 && j<lastindex(ops) && copy_offset(ops[j+1])==T
            j+=1
        end
        block=emit_pipeline_operations(ops[i:j],e,buffer)
        push!(lowered,T==0 ? block : guarded_block(guard(T),block))
        i=j+1
    end
    Expr(:block,lowered...)
end
guarded_block(exists::Bool,block)=exists ? block : nothing
guarded_block(exists,block)=:(if $exists; $block; end)

"""Lower an exact-tile pipeline into the existing kernel's `kstart`, `K`, `k0` scope.

With several shared buffers the loop carries the current tile's physical buffer
in `pipeline_buffer` and rotates it after every tile, as Tensile does with
ExpandPointerSwap=0. Emitters receive physical buffers: integers, or a uniform
runtime expression of `pipeline_buffer`. Solution 71's ExpandPointerSwap=1 form
(steady state unrolled once per buffer with constant offsets) is not used: on
gfx1151 it kept every buffer's loop-invariant LDS addresses live and spilled
384 VGPRs, accumulators included, inside the loop.

A schedule copying D > 1 tiles ahead (a ring of D+1 buffers) runs its steady state
unguarded while tile t+D exists, then guarded for the last D-1 tiles. There and in
the prologue each run of copies for tile t+T sits in one uniform branch on
`k0 + T*BK < K`, as CUTLASS clears the copy predicates of the tiles past the end
while it drains its pipes. Publications stay unconditional workgroup barriers.

The caller must select a qualified compiler phase-boundary implementation before
claiming a bounded operand-slot plan. This generator does not inspect disassembly
or convert scheduling hints into synchronization.

A schedule of distance 0 ([`whole_tile_schedule`](@ref)) runs every tile through its
steady state in one loop. `expand=true` lowers Tensile's ExpandPointerSwap form
([`expanded_pipeline`](@ref)).
"""
function pipeline_body(schedule::PipelineSchedule,BK::Integer,I::Type{<:Integer},@nospecialize(emitters);expand::Bool=false)
    0<BK<=typemax(I) || throw(ArgumentError("pipeline K tile must fit the index type"))
    validate_pipeline_schedule(schedule)
    n=schedule.shared_buffers
    D=pipeline_distance(schedule)
    max(D,n)*BK<=typemax(I) || throw(ArgumentError("pipeline distance must fit the index type"))
    D==0 && return quote
        k0=kstart
        while k0<K
            $(emit_pipeline_operations(schedule.steady,emitters,b->physical_buffer(n,0,b,I)))
            k0+=$I($BK)
        end
    end
    exists(T)=:(k0+$I($(T*BK))<K)
    prologue=emit_guarded_operations(schedule.prologue,emitters,b->physical_buffer(n,0,b,I),exists)
    expand && return quote
        k0=kstart
        if k0<K
            $prologue
            $(expanded_pipeline(schedule,BK,I,emitters))
        end
    end
    current=n==1 ? 0 : :pipeline_buffer
    buffer(tile)=b->physical_buffer(n,tile,b,I)
    lower(ops,tile)=emit_pipeline_operations(ops,emitters,buffer(tile))
    guarded(ops,tile)=emit_guarded_operations(ops,emitters,buffer(tile),exists)
    steady=lower(schedule.steady,current)
    drain=lower(schedule.drain,current)
    advance=n==1 ? :(k0+=$I($BK)) : quote
        k0+=$I($BK)
        pipeline_buffer=$(physical_buffer(n,:pipeline_buffer,1,I))
    end
    # The last D-1 steady tiles copy for tiles that may lie past K.
    tail=D==1 ? nothing : quote
        while k0+$I($BK)<K
            $(guarded(schedule.steady,current))
            $advance
        end
    end
    quote
        k0=kstart
        if k0<K
            $prologue
            $(n==1 ? nothing : :(pipeline_buffer=$I(0)))
            while k0+$I($(D*BK))<K
                $steady
                $advance
            end
            $tail
            $drain
        end
    end
end

"""
    expanded_pipeline(schedule, BK, I, emitters)

The loop of Tensile's ExpandPointerSwap (Common.py 714-717, `loopCopies`, KernelWriter.py
3186-3212): the steady state once per shared buffer, each copy with constant buffer
offsets, so a loop iteration starts at a tile whose physical buffer is 0. It runs while
every copy's tile is a steady one and the first copy's copies all exist, `span` =
max(distance, buffers) tiles ahead; a copy's copies whose tile may lie past K sit in a
uniform branch. The `span` or fewer tiles left after it lower by their count, each with
its constant buffer: steady tiles whose copies past the last tile are left out (Tensile's
NoGlobalLoadLoop), then the drain (its NoLoadLoop).
"""
function expanded_pipeline(schedule::PipelineSchedule,BK::Integer,I::Type{<:Integer},@nospecialize(emitters))
    n=schedule.shared_buffers; span=max(pipeline_distance(schedule),n)
    constant(j)=b->physical_buffer(n,j,b,I)
    advance=:(k0+=$I($BK))
    copies=[emit_guarded_operations(schedule.steady,emitters,constant(j),T->j+T<=span || :(k0+$I($(T*BK))<K))
            for j in 0:n-1]
    loop=:(while k0+$I($(span*BK))<K; $(Expr(:block,(:($c; $advance) for c in copies)...)); end)
    # `left` tiles remain, from a tile whose physical buffer is 0.
    remainder(left)=begin
        drain=emit_pipeline_operations(schedule.drain,emitters,constant(left-1))
        left==1 && return drain
        tiles=[emit_guarded_operations(schedule.steady,emitters,constant(j),T->j+T<left) for j in 0:left-2]
        quote
            if k0+$I($((left-1)*BK))<K
                $(Expr(:block,(:($t; $advance) for t in tiles)...))
                $drain
            else
                $(remainder(left-1))
            end
        end
    end
    quote
        $loop
        $(remainder(span))
    end
end

"""
    guarded_pipeline_body(schedule, BK, I, lowering)

A schedule of distance 0 over guarded copies, after Tensile's unrolled loop and tail
loop and CuTe's residue tile. `lowering(access)` gives the `setup` and `emitters` of the
copies for a [`BlockAccess`](@ref). Whole K tiles run the steady state with one uniform
choice per workgroup, not per tile: an `interior` workgroup's copies are exact, a
workgroup at the edge of C copies [`Shifted`](@ref) blocks. A branch between two copies
inside the loop cost the cooperative-matrix kernel 40% on aligned shapes (70.7 -> 45
TFLOPS at 2304x4096x576 on a 7900 XTX). Then every workgroup runs the [`Residue`](@ref)
tile, if K has one, once (Tensile's tail loop, KernelWriter.py 3311). Each edge copy's
addresses are set up where it runs, not hoisted with the interior ones.
"""
function guarded_pipeline_body(schedule::PipelineSchedule,BK::Integer,I::Type{<:Integer},@nospecialize(lowering))
    validate_pipeline_schedule(schedule)
    pipeline_distance(schedule)==0 && schedule.shared_buffers==1 ||
        throw(ArgumentError("guarded copies lower only one-buffer schedules without register prefetch"))
    0<BK<=typemax(I) || throw(ArgumentError("pipeline K tile must fit the index type"))
    tile(l)=emit_pipeline_operations(schedule.steady,l.emitters,b->physical_buffer(1,0,b,I))
    shifted=lowering(Shifted()); residue=lowering(Residue())
    quote
        k0=kstart
        if interior
            while k0+$I($BK)<=K
                $(tile(lowering(Interior())))
                k0+=$I($BK)
            end
        else
            $(shifted.setup)
            while k0+$I($BK)<=K
                $(tile(shifted))
                k0+=$I($BK)
            end
        end
        if k0<K
            $(residue.setup)
            $(tile(residue))
        end
    end
end
