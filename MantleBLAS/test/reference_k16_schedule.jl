module ReferenceK16ScheduleTests
using Test, LinearAlgebra, Random, Mantle
import Shaders
import MantleBLAS as MB
import KernelInterface as KI

# Source solution55, Tensile 8faffed0f, KernelWriterAssembly.py1344 clamps
# PrefetchLocalRead=1 to LoopIters-1=0. The independent steady order below follows
# saved kernel-1024.asm374–512, not the schedule constructor's implementation.
function expected_steady()
    ops=MB.PipelineOperation[]
    append!(ops,[MB.LoadOperand{:A,0,f,0,0}() for f in 0:3])
    append!(ops,[MB.LoadOperand{:B,0,f,0,0}() for f in 0:3])
    for q in 0:15
        q<4 && push!(ops,MB.ReadGlobal{:A,q,1}())
        4<=q<8 && push!(ops,MB.ReadGlobal{:B,q-4,1}())
        q==14 && push!(ops,MB.ReleaseShared{0}())
        if q==15
            append!(ops,[MB.WriteShared{:A,f,0,1}() for f in 0:3])
            append!(ops,[MB.WriteShared{:B,f,0,1}() for f in 0:3])
        end
        push!(ops,MB.MatrixUpdate{0,q%4,q÷4,0}())
    end
    push!(ops,MB.FinishOperandPhase{0,0}(),MB.PublishShared{0,1}())
    Tuple(ops)
end

# Independent host execution of logical fragment dataflow. It does not use
# PipelineProof or native fragment ownership. Integer-valued Float64 inputs make
# blocked and ordinary matrix multiplication exactly comparable.
mutable struct FragmentState
    global_values::Dict{Tuple{Symbol,Int},Matrix{Float64}}
    pending::Dict{Tuple{Symbol,Int},Matrix{Float64}}
    shared::Dict{Tuple{Symbol,Int},Matrix{Float64}}
    operands::Dict{Tuple{Symbol,Int},Matrix{Float64}}
    output::Matrix{Float64}
    released::Bool
end
FragmentState()=FragmentState(Dict(),Dict(),Dict(),Dict(),zeros(64,64),false)

step!(s,::MB.CompilerBoundary,a,b,k)=nothing
function step!(s,::MB.ReadGlobal{O,C,T},a,b,k) where {O,C,T}
    key=(O,C);haskey(s.global_values,key) && error("unconsumed global fragment")
    kr=k+16T+1:k+16T+16;fr=16C+1:16C+16
    s.global_values[key]=O===:A ? a[fr,kr] : b[kr,fr]
end
function step!(s,::MB.WriteShared{O,C,B,T},a,b,k) where {O,C,B,T}
    isempty(s.shared) || s.released || error("overwrite before collective release")
    key=(O,C);haskey(s.pending,key) && error("duplicate shared copy")
    s.pending[key]=pop!(s.global_values,key)
end
function step!(s,::MB.PublishShared,a,b,k)
    length(s.pending)==8 || error("incomplete shared tile")
    s.shared=copy(s.pending);empty!(s.pending);s.released=false
end
function step!(s,::MB.LoadOperand{O,P,F,S,B},a,b,k) where {O,P,F,S,B}
    P==S==B==0 || error("one-phase fixture coordinate")
    s.released && error("read after collective release")
    key=(O,F);haskey(s.operands,key) && error("live operand overwritten")
    s.operands[key]=copy(s.shared[key])
end
function step!(s,::MB.MatrixUpdate{P,R,C,S},a,b,k) where {P,R,C,S}
    P==S==0 || error("one-phase fixture coordinate")
    rr=16R+1:16R+16;cc=16C+1:16C+16
    s.output[rr,cc].+=s.operands[(:A,R)]*s.operands[(:B,C)]
end
step!(s,::MB.FinishOperandPhase,a,b,k)=empty!(s.operands)
step!(s,::MB.ReleaseShared,a,b,k)=(s.released=true;nothing)

function simulate(schedule,a,b,start,tiles)
    state=FragmentState()
    if tiles>0
        foreach(op->step!(state,op,a,b,start),schedule.prologue)
        for tile in 0:tiles-1
            ops=tile==tiles-1 ? schedule.drain : schedule.steady
            foreach(op->step!(state,op,a,b,start+16tile),ops)
            isempty(state.operands) && isempty(state.global_values) && isempty(state.pending) ||
                error("live values remain at tile boundary")
        end
    end
    state.output
end

function cpu()
    @testset "one-phase reference cadence and lifetime" begin
        s=MB.reference_pipeline_schedule(phases=1)
        raw=filter(x->!(x isa MB.CompilerBoundary),s.steady)
        @test raw==expected_steady()
        @test MB.validate_pipeline_schedule(s)
        @test (s.phases,s.operand_slots,s.shared_buffers)==(1,1,1)
        @test count(x->x isa MB.CompilerBoundary,s.steady)==21
        @test count(x->x isa MB.MatrixUpdate,s.steady)==16
        @test count(x->x isa MB.FinishOperandPhase,s.steady)==1
        @test count(x->x isa MB.MatrixUpdate,s.drain)==16
        @test all(x->!(x isa Union{MB.ReadGlobal,MB.WriteShared,MB.PublishShared,MB.ReleaseShared,MB.CompilerBoundary}),s.drain)
        @test filter(x->!(x isa MB.CompilerBoundary),s.steady)==
            MB.reference_pipeline_schedule(phases=1,compiler_order=false).steady
        # Every global copy is enclosed by compiler ordering points, but the
        # only collective rendezvous operations remain release and publication.
        for i in findall(x->x isa Union{MB.ReadGlobal,MB.ReleaseShared},s.steady)
            @test s.steady[i-1] isa MB.CompilerBoundary
            @test s.steady[i+1] isa MB.CompilerBoundary
        end
        replace_steady(ops)=MB.PipelineSchedule(s.prologue,ops,s.drain,
            s.phases,s.rows,s.columns,s.operand_slots,s.shared_buffers,s.copies_a,s.copies_b)
        @test_throws ArgumentError MB.validate_pipeline_schedule(replace_steady(
            filter(x->!(x isa MB.ReleaseShared),s.steady)))
        @test_throws ArgumentError MB.validate_pipeline_schedule(replace_steady(
            (MB.ReleaseShared{0}(),s.steady...)))
        @test_throws ArgumentError MB.validate_pipeline_schedule(replace_steady(
            filter(x->!(x isa MB.MatrixUpdate{0,3,3,0}),s.steady)))
    end
    @testset "one-phase independent numerical dataflow" begin
        for tiles in (0,1,2,3,7),start in (0,16,48),ordered in (false,true)
            rng=MersenneTwister(3100+tiles+start)
            stop=start+16tiles
            a=Float64.(rand(rng,-4:4,64,stop));b=Float64.(rand(rng,-4:4,stop,64))
            schedule=MB.reference_pipeline_schedule(phases=1,compiler_order=ordered)
            actual=simulate(schedule,a,b,start,tiles)
            @test actual==a[:,start+1:stop]*b[start+1:stop,:]
        end
    end
end

function supported(d)
    plan=MB.reference_plan(depth=16,stagger=0);caps=Mantle.caps(d)
    shape=Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope())
    MB.supported(MB.Coop,caps,Float16,Float16) && Shaders.supports_coopmat_mapped(d,shape) &&
        Shaders.supports_compiler_phase_boundary(d) && Mantle.supports_workgroup_bound(d) &&
        caps.workgrouplimit>=256 && MB.wgsize(MB.plan_config(plan))<=128 &&
        MB.recipe_shared_bytes(plan)<=caps.sharedbudget
end

# Pass ReferencePipelineKernelTests.check from the normal test entry. That
# independent checker includes alpha/beta/bias/abs, offset output sentinels and
# A/B preservation; its CPU reference never calls the plan or schedule generator.
function gpu(d,checkcase)
    @testset "one-phase K16 reference pipeline" begin
        @test supported(d)
        plan=MB.reference_plan(depth=16,stagger=0)
        @test MB.bounded_reference_pipeline(plan)
        @testset "K=$k transpose=$ta/$tb" for (k,ta,tb) in
            ((0,false,false),(16,false,false),(32,true,false),(48,false,true),(112,true,true))
            checkcase(d,plan,128,128,k;ta,tb)
        end
        checkcase(d,plan,256,256,48;output=Float16)
        checkcase(d,plan,128,128,48;splits=2)
        checkcase(d,plan,128,128,32;splits=3)
    end
end
end
