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
    # A run of copies before one update is a single compiler region, so the backend issues
    # it as one clause: fencing each copy of the 512^3 tuned pick (twelve copies, two
    # before each of phase 0's first six updates) cost 2.5% on gfx1151.
    @testset "Copy runs are fenced as a whole" begin
        shape=(phases=4,rows=2,columns=4,copies_a=4,copies_b=8)
        steady=MB.reference_pipeline_schedule(;shape...).steady
        copies=findall(x->x isa MB.ReadGlobal,steady)
        runs=[copies[i:i+1] for i in 1:2:length(copies)]
        @test length(runs)==6
        @test all(r->r[2]==r[1]+1,runs)
        @test all(r->steady[r[1]-1] isa MB.CompilerBoundary && steady[r[2]+1] isa MB.CompilerBoundary,runs)
        @test all(r->steady[r[2]+2] isa MB.MatrixUpdate{0},runs)
        @test filter(x->!(x isa MB.CompilerBoundary),steady)==
            MB.reference_pipeline_schedule(;shape...,compiler_order=false).steady
    end
    @testset "Pipeline schedule dependencies" begin
        s=MB.reference_pipeline_schedule()
        @test s.steady isa Vector{MB.PipelineOperation}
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
    # A Config's schedule was a tuple of its operations' singleton types, a new type per
    # tile shape, and its validation and lowering compiled per shape: 12 s of the 26 s the
    # first kernel generator of a 32-phase OuterProduct tile took, 2-3 s for any other
    # Config (2026-12-08). A new shape now compiles none of the code per operation.
    @testset "Schedules of new shapes compile no new per-operation code" begin
        emitters=(read_global=(op,c,t)->nothing,write_shared=(op,c,b,t)->nothing,
            load_operand=(op,p,f,slot,b)->nothing,matrix_update=(p,i,j,slot)->nothing,phase_boundary=(p,slot)->nothing)
        instances(f)=sum(m->count(!isnothing,Base.specializations(m)),methods(f))
        functions=(MB.prove_operation!,MB.emit_pipeline_operation,MB.tile_offset,MB.copy_offset,
                   MB.reads_global,MB.writes_shared,MB.releases_shared,MB.publishes_shared)
        lower(s)=MB.pipeline_body(s,16,Int32,emitters;expand=s.shared_buffers==2 && MB.pipeline_distance(s)==2)
        lower(MB.reference_pipeline_schedule(phases=3,rows=2,columns=3,copies_a=2,copies_b=3))
        lower(MB.whole_tile_schedule(phases=2,rows=3,columns=2,copies_a=3,copies_b=1))
        lower(MB.register_ahead_schedule(phases=2,rows=2,columns=2,copies_a=1,copies_b=2))
        before=map(instances,functions)
        lower(MB.reference_pipeline_schedule(phases=7,rows=3,columns=2,copies_a=5,copies_b=1))
        lower(MB.reference_pipeline_schedule(phases=5,buffers=3,rows=1,columns=4,copies_a=2,copies_b=6))
        lower(MB.whole_tile_schedule(phases=9,rows=4,columns=1,copies_a=7,copies_b=2,streamed=:A))
        lower(MB.register_ahead_schedule(phases=6,rows=1,columns=3,copies_a=4,copies_b=4))
        @test map(instances,functions)==before
    end
end
end
