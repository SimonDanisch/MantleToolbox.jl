module ReferenceTwoBufferScheduleTests
using Test, LinearAlgebra, Random, Mantle
import Shaders
import MantleBLAS as MB
import KernelInterface as KI

# Source solution71, Tensile 8faffed0f: 1LDSBuffer=0, ScheduleIterAlg=1, effective
# PrefetchLocalRead 0. The independent steady order below follows the saved
# kernel-512.asm 359–577 at whole-fragment granularity, not the constructor:
# A0 A1 | eight next-tile copies | A2 A3 B0..B3 | first shared write | 16 updates |
# phase-1 loads | seven shared writes | 16 updates | one rendezvous.
function expected_steady()
    ops=MB.PipelineOperation[]
    load(phase,op,f)=MB.LoadOperand{op,phase,f,0,0}()
    push!(ops,load(0,:A,0),load(0,:A,1))
    append!(ops,[MB.ReadGlobal{:A,c,1}() for c in 0:3])
    append!(ops,[MB.ReadGlobal{:B,c,1}() for c in 0:3])
    push!(ops,load(0,:A,2),load(0,:A,3))
    append!(ops,[load(0,:B,f) for f in 0:3])
    push!(ops,MB.WriteShared{:A,0,1,1}())
    append!(ops,[MB.MatrixUpdate{0,q%4,q÷4,0}() for q in 0:15])
    push!(ops,MB.FinishOperandPhase{0,0}())
    append!(ops,[load(1,:A,f) for f in 0:3])
    append!(ops,[load(1,:B,f) for f in 0:3])
    append!(ops,[MB.WriteShared{:A,c,1,1}() for c in 1:3])
    append!(ops,[MB.WriteShared{:B,c,1,1}() for c in 0:3])
    append!(ops,[MB.MatrixUpdate{1,q%4,q÷4,0}() for q in 0:15])
    push!(ops,MB.FinishOperandPhase{1,0}())
    push!(ops,MB.SharedRendezvous{(MB.PublishShared{1,1}(),MB.ReleaseShared{0}())}())
    ops
end

# Independent host execution of logical fragment dataflow through rotating
# physical shared buffers. It does not use PipelineProof. Tile t's relative
# buffer B is physical mod(t+B, buffers); integer-valued Float64 inputs make
# blocked and ordinary matrix multiplication exactly comparable.
mutable struct RotatingState
    buffers::Int
    depth::Int
    global_values::Dict{Tuple{Symbol,Int},Matrix{Float64}}
    pending::Dict{Int,Tuple{Int,Dict{Tuple{Symbol,Int},Matrix{Float64}}}}
    shared::Dict{Int,Dict{Tuple{Symbol,Int},Matrix{Float64}}}
    published::Dict{Int,Int}
    released::Set{Int}
    operands::Dict{Tuple{Symbol,Int},Tuple{Int,Matrix{Float64}}}
    output::Matrix{Float64}
end
RotatingState(buffers,phases)=RotatingState(buffers,16phases,Dict(),Dict(),Dict(),Dict(),Set(),Dict(),zeros(64,64))
physical(s,tile,b)=mod(tile+b,s.buffers)

step!(s,::MB.CompilerBoundary,a,b,start,tile)=nothing
function step!(s,::MB.ReadGlobal{O,C,T},a,b,start,tile) where {O,C,T}
    key=(O,C);haskey(s.global_values,key) && error("unconsumed global fragment")
    kr=start+s.depth*(tile+T)+1:start+s.depth*(tile+T+1);fr=16C+1:16C+16
    s.global_values[key]=O===:A ? a[fr,kr] : b[kr,fr]
end
function step!(s,::MB.WriteShared{O,C,B,T},a,b,start,tile) where {O,C,B,T}
    buffer=physical(s,tile,B)
    haskey(s.shared,buffer) && !(buffer in s.released) && error("overwrite before collective release")
    target,values=get!(()->(tile+T,Dict{Tuple{Symbol,Int},Matrix{Float64}}()),s.pending,buffer)
    target==tile+T || error("writes of two tiles into one buffer")
    haskey(values,(O,C)) && error("duplicate shared copy")
    values[(O,C)]=pop!(s.global_values,(O,C))
end
function step!(s,::MB.PublishShared{B,T},a,b,start,tile) where {B,T}
    buffer=physical(s,tile,B)
    target,values=pop!(s.pending,buffer)
    target==tile+T && length(values)==8 || error("incomplete shared tile")
    s.shared[buffer]=values;s.published[buffer]=target;delete!(s.released,buffer)
end
function step!(s,::MB.ReleaseShared{B},a,b,start,tile) where B
    buffer=physical(s,tile,B)
    get(s.published,buffer,-1)==tile || error("release of a buffer not holding this tile")
    push!(s.released,buffer)
end
step!(s,::MB.SharedRendezvous{E},a,b,start,tile) where E=foreach(e->step!(s,e,a,b,start,tile),E)
function step!(s,::MB.LoadOperand{O,P,F,S,B},a,b,start,tile) where {O,P,F,S,B}
    S==0 || error("one operand slot")
    buffer=physical(s,tile,B)
    get(s.published,buffer,-1)==tile || error("read of a buffer not holding this tile")
    buffer in s.released && error("read after collective release")
    haskey(s.operands,(O,F)) && error("live operand overwritten")
    block=s.shared[buffer][(O,F)];k=16P+1:16P+16
    s.operands[(O,F)]=(P,O===:A ? block[:,k] : block[k,:])
end
function step!(s,::MB.MatrixUpdate{P,R,C,S},a,b,start,tile) where {P,R,C,S}
    (pa,x)=s.operands[(:A,R)];(pb,y)=s.operands[(:B,C)]
    pa==pb==P || error("operand of another phase")
    s.output[16R+1:16R+16,16C+1:16C+16].+=x*y
end
function step!(s,::MB.FinishOperandPhase{P},a,b,start,tile) where P
    all(v->first(v)==P,values(s.operands)) || error("phase finish with foreign operands")
    empty!(s.operands)
end

function simulate(schedule,a,b,start,tiles)
    state=RotatingState(schedule.shared_buffers,schedule.phases)
    if tiles>0
        foreach(op->step!(state,op,a,b,start,0),schedule.prologue)
        for tile in 0:tiles-1
            ops=tile==tiles-1 ? schedule.drain : schedule.steady
            foreach(op->step!(state,op,a,b,start,tile),ops)
            isempty(state.operands) && isempty(state.global_values) && isempty(state.pending) ||
                error("live values remain at tile boundary")
        end
    end
    state.output
end

write_target(::MB.WriteShared{O,C,B,T}) where {O,C,B,T}=(B,T)
retarget(x,buffer)=x
retarget(::MB.WriteShared{O,C,B,T},buffer) where {O,C,B,T}=MB.WriteShared{O,C,buffer,T}()

function symbolic_barriers(x)
    x isa Expr || return x
    x.head===:call && x.args[1]==:(KI.barrier) && return :(push!(events,(:barrier,k0)))
    x.head===:call && x.args[1]==:(Shaders.compiler_phase_boundary) && return :(push!(events,(:compiler_point,k0)))
    Expr(x.head,map(symbolic_barriers,x.args)...)
end

function cpu()
    s=MB.reference_pipeline_schedule(phases=2,buffers=2)
    raw=MB.reference_pipeline_schedule(phases=2,buffers=2,compiler_order=false)
    with_steady(ops;buffers=s.shared_buffers)=MB.PipelineSchedule(s.prologue,ops,s.drain,
        s.phases,s.rows,s.columns,s.operand_slots,buffers,s.copies_a,s.copies_b)
    @testset "two-buffer reference cadence" begin
        @test raw.steady==expected_steady()
        @test filter(x->!(x isa MB.CompilerBoundary),s.steady)==raw.steady
        @test MB.validate_pipeline_schedule(s)
        @test (s.phases,s.operand_slots,s.shared_buffers)==(2,1,2)
        # One workgroup rendezvous per tile, carrying both shared effects.
        rendezvous=filter(x->x isa Union{MB.PublishShared,MB.ReleaseShared,MB.SharedRendezvous},s.steady)
        @test rendezvous==[MB.SharedRendezvous(MB.PublishShared{1,1}(),MB.ReleaseShared{0}())]
        @test s.prologue[end]===MB.PublishShared{0,0}()
        @test all(x->x isa Union{MB.LoadOperand,MB.MatrixUpdate,MB.FinishOperandPhase},s.drain)
        @test count(x->x isa MB.MatrixUpdate,s.steady)==count(x->x isa MB.MatrixUpdate,s.drain)==32
        # Writes split as Tensile's SIA1 distributes them: one in phase 0, seven in phase 1.
        finish=findfirst(x->x isa MB.FinishOperandPhase,raw.steady)
        @test count(x->x isa MB.WriteShared,raw.steady[1:finish])==1
        @test count(x->x isa MB.WriteShared,raw.steady[finish:end])==7
        @test all(x->write_target(x)==(1,1),filter(x->x isa MB.WriteShared,raw.steady))
        # Compiler order: the run of copies, the rendezvous and write runs enclosed.
        @test count(x->x isa MB.CompilerBoundary,s.steady)==8
        copies=findall(x->x isa MB.ReadGlobal,s.steady)
        @test copies==first(copies):first(copies)+7
        @test s.steady[first(copies)-1] isa MB.CompilerBoundary && s.steady[last(copies)+1] isa MB.CompilerBoundary
        for i in findall(x->x isa MB.SharedRendezvous,s.steady)
            @test s.steady[i-1] isa MB.CompilerBoundary
            @test s.steady[i+1] isa MB.CompilerBoundary
        end
        writes=findall(x->x isa MB.WriteShared,s.steady)
        @test [s.steady[i-1] isa MB.CompilerBoundary for i in writes]==[true,true,false,false,false,false,false,false]
        @test [s.steady[i+1] isa MB.CompilerBoundary for i in writes]==[true,false,false,false,false,false,false,true]
        @test !any(x->x isa MB.CompilerBoundary,s.drain)
        # The read split is a recipe parameter in whole operand fragments.
        for n in 0:8
            r=MB.reference_pipeline_schedule(phases=2,buffers=2,loads_before_copies=n,compiler_order=false)
            @test findfirst(x->x isa MB.ReadGlobal,r.steady)==n+1
            @test count(x->x isa MB.LoadOperand,r.steady[1:n])==n
        end
        one=MB.reference_pipeline_schedule(phases=1,buffers=2,compiler_order=false)
        @test MB.validate_pipeline_schedule(one)
        @test findfirst(x->x isa MB.WriteShared,one.steady)>findlast(x->x isa MB.LoadOperand,one.steady)
        @test findlast(x->x isa MB.WriteShared,one.steady)<findfirst(x->x isa MB.MatrixUpdate,one.steady)
    end
    @testset "two-buffer validation rejects illegal schedules" begin
        invalid(ops;kwargs...)=MB.validate_pipeline_schedule(with_steady(Tuple(ops);kwargs...))
        steady=collect(raw.steady)
        last_op=length(steady)
        # No rendezvous: the next tile reads an unpublished buffer.
        @test_throws ArgumentError invalid(steady[1:end-1])
        # Publication without release: the following tile overwrites a live buffer.
        @test_throws ArgumentError invalid([steady[1:end-1];MB.PublishShared{1,1}()])
        # Release without publication.
        @test_throws ArgumentError invalid([steady[1:end-1];MB.ReleaseShared{0}()])
        # Two separate barriers are legal, publication first or release first.
        @test MB.validate_pipeline_schedule(with_steady(Tuple([steady[1:end-1];MB.PublishShared{1,1}();MB.ReleaseShared{0}()])))
        # Writing the next tile into the buffer still being read.
        @test_throws ArgumentError invalid(map(x->retarget(x,0),steady))
        # Reading the next tile's buffer.
        early=map(x->x===MB.LoadOperand{:B,1,3,0,0}() ? MB.LoadOperand{:B,1,3,0,1}() : x,steady)
        @test_throws ArgumentError invalid(early)
        # The first shared write before its global copy.
        first_write=findfirst(x->x isa MB.WriteShared,steady)
        @test_throws ArgumentError invalid([steady[first_write];deleteat!(copy(steady),first_write)])
        # Phase-1 operands loaded before the phase-0 slot is finished.
        finish=findfirst(x->x isa MB.FinishOperandPhase,steady)
        @test_throws ArgumentError invalid([steady[1:finish-2];steady[finish+1];steady[finish-1:finish];steady[finish+2:end]])
        # A missing product.
        @test_throws ArgumentError invalid(filter(x->x!==MB.MatrixUpdate{1,3,3,0}(),steady))
        # The same order is illegal with one shared buffer.
        @test_throws ArgumentError invalid(steady;buffers=1)
        # Rendezvous construction and IR contract.
        @test_throws ArgumentError MB.SharedRendezvous(MB.PublishShared{1,1}())
        @test_throws ArgumentError MB.SharedRendezvous(MB.PublishShared{0,1}(),MB.ReleaseShared{0}())
        @test_throws ArgumentError invalid([steady[1:end-1];MB.SharedRendezvous{(MB.PublishShared{1,1}(),)}();MB.ReleaseShared{0}()])
        @test_throws ArgumentError invalid([steady[1:end-1];MB.SharedRendezvous(MB.PublishShared{1,1}(),MB.ReleaseShared{1}())])
        @test_throws ArgumentError MB.reference_pipeline_schedule(buffers=0)
        @test_throws ArgumentError MB.reference_pipeline_schedule(buffers=2,loads_before_copies=9)
        @test_throws ArgumentError MB.reference_pipeline_schedule(buffers=1,loads_before_copies=2)
        @test last_op==length(raw.steady)
    end
    @testset "two-buffer independent numerical dataflow" begin
        for phases in (1,2),tiles in (0,1,2,3,4,5,8),start in (0,32,96),ordered in (false,true)
            rng=MersenneTwister(7100+16phases+tiles+start)
            stop=start+16phases*tiles
            a=Float64.(rand(rng,-4:4,64,stop));b=Float64.(rand(rng,-4:4,stop,64))
            schedule=MB.reference_pipeline_schedule(;phases,buffers=2,compiler_order=ordered)
            @test simulate(schedule,a,b,start,tiles)==a[:,start+1:stop]*b[start+1:stop,:]
        end
        # The simulator itself rejects the one-buffer reuse the proof rejects.
        a=ones(64,96);b=ones(96,64)
        @test_throws ErrorException simulate(with_steady(raw.steady;buffers=1),a,b,0,3)
    end
    @testset "two-buffer generated control flow" begin
        emitters=(
            read_global=(op,c,t)->:(push!(events,(:read,$(QuoteNode(op)),$c,k0+$(32t)))),
            write_shared=(op,c,b,t)->:(push!(events,(:write,$(QuoteNode(op)),$c,$b,k0+$(32t)))),
            load_operand=(op,p,f,slot,b)->:(push!(events,(:operand,$(QuoteNode(op)),$p,$f,$slot,$b,k0))),
            matrix_update=(p,i,j,slot)->:(push!(events,(:matrix,$p,$i,$j,$slot,k0))),
            phase_boundary=(p,slot)->:(push!(events,(:phase_end,$p,$slot,k0))))
        body=symbolic_barriers(MB.pipeline_body(s,32,Int32,emitters))
        f=Core.eval(@__MODULE__,:(function(kstart,K)
            events=Any[]
            $body
            events
        end))
        for tiles in 0:6,start in (0,64)
            events=Base.invokelatest(f,Int32(start),Int32(start+32tiles))
            tile(k)=(k-start)÷32
            reads=filter(x->first(x)===:read,events)
            @test length(reads)==8tiles
            @test Set(last(x) for x in reads)==Set(start:32:start+32tiles-1)
            @test length(filter(x->first(x)===:matrix,events))==32tiles
            @test length(filter(x->first(x)===:barrier,events))==tiles
            @test length(filter(x->first(x)===:compiler_point,events))==8*max(tiles-1,0)
            @test length(filter(x->first(x)===:phase_end,events))==2tiles
            # Physical buffers rotate every tile, including the drain's runtime buffer.
            operands=filter(x->first(x)===:operand,events)
            @test length(operands)==16tiles
            @test all(x->x[6]==tile(x[7])%2,operands)
            writes=filter(x->first(x)===:write,events)
            @test length(writes)==8tiles
            @test all(x->x[4]==tile(x[5])%2,writes)
            # Every tile's shared writes complete before its operand loads begin.
            for t in 1:tiles-1
                written=findlast(x->first(x)===:write && x[5]==start+32t,events)
                first_read=findfirst(x->first(x)===:operand && x[7]==start+32t,events)
                @test written<first_read
            end
        end
        @test_throws ArgumentError MB.pipeline_body(s,0,Int32,emitters)
    end
    @testset "two-buffer plan, arena and copy bases" begin
        plan=MB.reference_plan(depth=32,buffers=2)
        cfg=MB.plan_config(plan);p=MB.params(cfg)
        @test MB.validate_plan(plan)
        @test MB.bounded_reference_pipeline(plan)
        @test (p.KA,p.ST,p.EXACT,p.G)==(2,2,true,1)
        @test MB.traversal_params(plan.traversal)==(;group=1,stagger=0,stagger_stride=0)
        @test MB.pipeline_params(plan.pipeline)==(;buffers=2,phases=2,operand_slots=1,prefetch=true)
        # Tensile solution71: LdsOffsetB 4096, LdsOffsetA_Blk 16384, LdsOffsetB_Blk 20480,
        # LdsNumElements 25088 halves = 50176 bytes.
        arena=MB.plan_placement(plan)
        @test arena===MB.SharedArena(25088,(4096,4608),((0,4096),(16384,20480)))
        @test MB.plan_storage(plan)==(4096,4608)
        @test MB.recipe_shared_bytes(plan)==50176
        @test [MB.shared_offset(arena,op,b) for op in (:A,:B),b in 0:1]==[0 16384;4096 20480]
        @test MB.shared_offset_code(arena,:B,1,2,Int32;unit=8)==:($Int32(2560))
        selected=MB.shared_offset_code(arena,:B,:buffer,2,Int32)
        @test [Core.eval(@__MODULE__,:(let buffer=$(Int32(b)); $selected end)) for b in 0:1]==[4096,20480]
        @test_throws MB.UnsupportedPlan MB.shared_offset_code(arena,:A,2,2,Int32)
        @test_throws ArgumentError MB.SharedArena(25088,(4096,4608),((0,4096),(4096,20480)))
        @test_throws ArgumentError MB.SharedArena(25087,(4096,4608),((0,4096),(16384,20480)))
        # An arena requires the bounded lowering and one region per buffer.
        unbounded=MB.GemmPlan(cfg,plan.copy_a,plan.copy_b;matrix=plan.matrix,
            pipeline=MB.PipelinePlan(buffers=2,phases=2,operand_slots=2,prefetch=false),
            traversal=plan.traversal,storage_elements=arena)
        @test_throws MB.UnsupportedPlan MB.validate_plan(unbounded)
        single=MB.GemmPlan(cfg,plan.copy_a,plan.copy_b;matrix=plan.matrix,pipeline=plan.pipeline,
            traversal=plan.traversal,storage_elements=MB.SharedArena(8704,(4096,4608),((0,4096),)))
        @test_throws MB.UnsupportedPlan MB.validate_plan(single)
        separate=MB.GemmPlan(cfg,plan.copy_a,plan.copy_b;matrix=plan.matrix,pipeline=plan.pipeline,
            traversal=plan.traversal,storage_elements=(4096,4608))
        @test MB.validate_plan(separate)
        @test MB.recipe_shared_bytes(separate)==2*(4096+4608)*2
        # Global loads, not buffer loads: a lane offset per repetition (Tensile's VGPR
        # global read offsets).
        @test MB.copy_repetitions(plan.copy_a)===MB.copy_repetitions(plan.copy_b)===MB.LaneRepetitions()
        @test MB.copy_repetitions(MB.reference_plan(depth=32).copy_a)===MB.LaneRepetitions()
        # Shared copy bases of uniform repetitions: one lane offset per operand. B keeps
        # Tensile's write offsets 0/576/1152/1728 bytes; paired A stores 8-byte register
        # pairs of two rows, one block per fragment (offsets in elements from the first store).
        a=MB.shared_repetition_offsets(plan.copy_a,8);b=MB.shared_repetition_offsets(plan.copy_b,8)
        @test a.coordinate==((0,0),(0,1),(0,4),(0,5))
        @test a.destination==(0,128,1024,1152,2048,2176,3072,3200)
        @test b.coordinate==((0,0),(8,0),(16,0),(24,0))
        @test b.destination==(0,288,576,864)
        @test a.reference==b.reference==1
        # Padding every 12 elements scatters a lane's vectors over the padding.
        scattered=MB.CopyPlan(plan.copy_b.map,plan.copy_b.source,
            MB.compose_layout(MB.BlockPad(12,4),MB.Layout((128,32),(1,128))),
            MB.GlobalLoad(8;alignment_bytes=16,repetitions=MB.UniformRepetitions()))
        @test_throws MB.UnsupportedPlan MB.shared_repetition_offsets(scattered,8)
        uniform=MB.GemmPlan(cfg,MB.with_repetitions(plan.copy_a,MB.UniformRepetitions()),plan.copy_b;
            matrix=plan.matrix,pipeline=plan.pipeline,traversal=plan.traversal,storage_elements=MB.plan_storage(plan))
        program=MB.planned_copy_program(uniform,:A,:r,:vec,Float16,MB.UniformBase{Int64}())
        setup=string(program.setup)
        @test occursin("Avecplansi3 = Avecplansi1 + (Int32)(1024)",setup)
        @test !occursin("Avecplanlo1",setup)
        # Split K stays a single-buffered capability.
        legal(splits)=MB.executionlegal(MB.ExecutionChoice(plan,splits),Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32),
            512,512,512,Float16,Float16,false;Tc=Float32,mapped_supported=true,phase_supported=true)
        @test legal(1)
        @test !legal(2)
        @test !MB.executionlegal(MB.ExecutionChoice(plan,1),Mantle.DeviceCaps(true,16,32,32,50175,1024,20,32),
            512,512,512,Float16,Float16,false;Tc=Float32,mapped_supported=true,phase_supported=true)
    end
end

function supported(d)
    plan=MB.reference_plan(depth=32,buffers=2);caps=Mantle.caps(d)
    shape=Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope())
    MB.supported(MB.Coop,caps,Float16,Float16) && Shaders.supports_coopmat_mapped(d,shape) &&
        Shaders.supports_compiler_phase_boundary(d) &&
        caps.workgrouplimit>=256 && MB.wgsize(MB.plan_config(plan))<=128 &&
        MB.recipe_shared_bytes(plan)<=caps.sharedbudget
end

# Pass ReferencePipelineKernelTests.check from the normal test entry. Its CPU
# reference never calls the plan or schedule generator. One to five K tiles
# drain from both physical buffers after both predecessors; 512³ is the shape
# solution 71 wins. Split K is not a two-buffer capability.
function gpu(d,checkcase)
    @testset "two-buffer K32 reference pipeline" begin
        @test supported(d)
        plan=MB.reference_plan(depth=32,buffers=2)
        @test MB.bounded_reference_pipeline(plan)
        @testset "K=$k transpose=$ta/$tb" for (k,ta,tb) in
            ((0,false,false),(32,false,false),(64,true,false),(96,false,true),(128,true,true),(160,false,false))
            checkcase(d,plan,128,128,k;ta,tb)
        end
        checkcase(d,plan,256,256,96;output=Float16)
        checkcase(d,plan,512,512,512)
    end
end
end
