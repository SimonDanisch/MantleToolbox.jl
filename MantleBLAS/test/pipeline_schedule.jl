module PipelineScheduleTests
using Test
import Shaders
import MantleBLAS as MB

function with_operations(s;prologue=s.prologue,steady=s.steady,drain=s.drain)
    MB.PipelineSchedule(prologue,steady,drain,s.phases,s.rows,s.columns,
                        s.operand_slots,s.shared_buffers,s.copies_a,s.copies_b)
end

# Replace only real barrier calls in the CPU symbolic executor. This test does
# not purport to execute workgroup synchronization on one CPU thread.
function symbolic_barriers(x)
    x isa Expr || return x
    x.head===:call && x.args[1]==:(KI.barrier) && return :(push!(events,(:barrier,k0)))
    x.head===:call && x.args[1]==:(Shaders.compiler_phase_boundary) && return :(push!(events,(:compiler_point,k0)))
    Expr(x.head,map(symbolic_barriers,x.args)...)
end

function cpu()
    @testset "Pipeline schedule dependencies" begin
        s=MB.reference_pipeline_schedule()
        @test isbitstype(typeof(s))
        @test MB.validate_pipeline_schedule(s)
        @test count(x->x isa MB.CompilerBoundary,s.steady)==21
        unconstrained=MB.reference_pipeline_schedule(compiler_order=false)
        @test all(x->!(x isa MB.CompilerBoundary),unconstrained.steady)
        @test filter(x->!(x isa MB.CompilerBoundary),s.steady)==unconstrained.steady
        @test count(x->x isa MB.ReleaseShared,s.steady)==1
        @test count(x->x isa MB.PublishShared,s.steady)==1
        @test count(x->x isa MB.FinishOperandPhase,s.steady)==2
        @test all(x->!(x isa Union{MB.ReadGlobal,MB.WriteShared,MB.ReleaseShared,MB.PublishShared}),s.drain)
        no_release=filter(x->!(x isa MB.ReleaseShared),s.steady)
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;steady=no_release))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;prologue=s.prologue[1:end-1]))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;
            drain=(MB.ReadGlobal{:A,0,1}(),s.drain...)))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;
            prologue=(s.prologue[1],s.prologue...)))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;
            drain=filter(x->!(x isa MB.MatrixUpdate{1,3,3,0}),s.drain)))
        firstupdate=findfirst(x->x isa MB.MatrixUpdate,s.drain)
        duplicate=(s.drain[1:firstupdate]...,s.drain[firstupdate:end]...)
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;drain=duplicate))
        # Phase2 reuses the same physical register slot, so phase1 consumers
        # must all finish before its first fragment may overwrite that slot.
        premature=(s.drain[1:firstupdate-1]...,MB.LoadOperand{:A,1,0,0,0}(),s.drain[firstupdate:end]...)
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;drain=premature))
        # A local subgroup reaching this point is not sufficient. The schedule
        # must have issued all subgroup-local reads before the collective release.
        early_release=(s.steady[1:firstupdate-1]...,MB.ReleaseShared{0}(),s.steady[firstupdate:end]...)
        @test_throws ArgumentError MB.validate_pipeline_schedule(with_operations(s;steady=early_release))
    end
    @testset "Pipeline generated control flow" begin
        s=MB.reference_pipeline_schedule()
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
        for tiles in 0:3, start in (0,64)
            events=Base.invokelatest(f,Int32(start),Int32(start+32tiles))
            reads=filter(x->first(x)===:read,events)
            @test length(reads)==8tiles
            @test length(filter(x->first(x)===:matrix,events))==32tiles
            @test length(filter(x->first(x)===:barrier,events))==(tiles==0 ? 0 : 1+2*(tiles-1))
            @test Set(last(x) for x in reads)==Set(start:32:start+32tiles-1)
            @test length(filter(x->first(x)===:phase_end,events))==2tiles
        end
        @test_throws ArgumentError MB.pipeline_body(s,0,Int32,emitters)
    end
end
end
