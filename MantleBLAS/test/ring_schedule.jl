module RingScheduleTests
using Test, Random, Mantle
import MantleBLAS as MB
import KernelInterface as KI
using ..TestSupport

# Rings of three or more shared buffers (CUTLASS's MainloopSm80CpAsync): tile t copies
# tile t+N-1 into the buffer the previous rendezvous released, one rendezvous per tile,
# and the lowering skips the copies of tiles past the last one.
ring(N;phases=2,rows=2,columns=2,compiler_order=false)=MB.reference_pipeline_schedule(;
    phases,buffers=N,rows,columns,copies_a=rows,copies_b=columns,compiler_order)
with(s;prologue=s.prologue,steady=s.steady,drain=s.drain)=MB.PipelineSchedule(Tuple(prologue),
    Tuple(steady),Tuple(drain),s.phases,s.rows,s.columns,s.operand_slots,s.shared_buffers,s.copies_a,s.copies_b)

# Independent host execution of the logical dataflow, not PipelineProof. Copy c of A is
# fragment row block c of the tile (16 rows, all its K), copy c of B column block c; a
# copy or publication for a tile past the last is skipped, as the lowering skips it.
mutable struct RingState
    buffers::Int
    tiles::Int
    depth::Int
    copies::Int
    globals::Dict{Tuple{Symbol,Int},Tuple{Int,Matrix{Float64}}}
    pending::Dict{Int,Tuple{Int,Dict{Tuple{Symbol,Int},Matrix{Float64}}}}
    shared::Dict{Int,Tuple{Int,Dict{Tuple{Symbol,Int},Matrix{Float64}}}}
    released::Set{Int}
    operands::Dict{Tuple{Symbol,Int},Tuple{Int,Matrix{Float64}}}
    output::Matrix{Float64}
end
physical(s,tile,b)=mod(tile+b,s.buffers)
past(s,tile,T)=tile+T>=s.tiles

step!(s,::MB.CompilerBoundary,a,b,tile)=nothing
function step!(s,::MB.ReadGlobal{O,C,T},a,b,tile) where {O,C,T}
    past(s,tile,T) && return
    haskey(s.globals,(O,C)) && error("copy registers overwritten before their store")
    k=s.depth*(tile+T)+1:s.depth*(tile+T+1); f=16C+1:16C+16
    s.globals[(O,C)]=(tile+T,O===:A ? a[f,k] : b[k,f])
end
function step!(s,::MB.WriteShared{O,C,B,T},a,b,tile) where {O,C,B,T}
    past(s,tile,T) && return
    buffer=physical(s,tile,B)
    haskey(s.shared,buffer) && !(buffer in s.released) && error("store into a buffer not yet released")
    target,values=get!(()->(tile+T,Dict{Tuple{Symbol,Int},Matrix{Float64}}()),s.pending,buffer)
    target==tile+T || error("two tiles stored into one buffer")
    held,data=pop!(s.globals,(O,C))
    held==target || error("store of another tile's copy")
    values[(O,C)]=data
end
function step!(s,::MB.PublishShared{B,T},a,b,tile) where {B,T}
    past(s,tile,T) && return
    buffer=physical(s,tile,B)
    target,values=pop!(s.pending,buffer)
    target==tile+T && length(values)==s.copies || error("incomplete or foreign publication")
    s.shared[buffer]=(target,values); delete!(s.released,buffer)
end
function step!(s,::MB.ReleaseShared{B},a,b,tile) where B
    buffer=physical(s,tile,B)
    first(s.shared[buffer])==tile || error("release of a buffer not holding this tile")
    push!(s.released,buffer)
end
step!(s,::MB.SharedRendezvous{E},a,b,tile) where E=foreach(e->step!(s,e,a,b,tile),E)
function step!(s,::MB.LoadOperand{O,P,F,S,B},a,b,tile) where {O,P,F,S,B}
    buffer=physical(s,tile,B)
    held,values=s.shared[buffer]
    held==tile && !(buffer in s.released) || error("read of a buffer not holding this tile")
    k=16P+1:16P+16; block=values[(O,F)]
    s.operands[(O,F)]=(P,O===:A ? block[:,k] : block[k,:])
end
function step!(s,::MB.MatrixUpdate{P,R,C,S},a,b,tile) where {P,R,C,S}
    (pa,x)=s.operands[(:A,R)]; (pb,y)=s.operands[(:B,C)]
    pa==pb==P || error("operand of another phase")
    s.output[16R+1:16R+16,16C+1:16C+16].+=x*y
end
step!(s,::MB.FinishOperandPhase,a,b,tile)=empty!(s.operands)

function simulate(schedule,a,b,tiles)
    s=RingState(schedule.shared_buffers,tiles,16schedule.phases,schedule.copies_a+schedule.copies_b,
        Dict(),Dict(),Dict(),Set(),Dict(),zeros(16schedule.rows,16schedule.columns))
    if tiles>0
        foreach(op->step!(s,op,a,b,0),schedule.prologue)
        for tile in 0:tiles-1
            foreach(op->step!(s,op,a,b,tile),tile==tiles-1 ? schedule.drain : schedule.steady)
        end
    end
    isempty(s.globals) && isempty(s.pending) || error("copies left after the last tile")
    s.output
end

function symbolic_barriers(x)
    x isa Expr || return x
    x.head===:call && x.args[1]==:(KI.barrier) && return :(push!(events,(:barrier,k0)))
    x.head===:call && x.args[1]==:(Shaders.compiler_phase_boundary) && return :(push!(events,(:compiler_point,k0)))
    Expr(x.head,map(symbolic_barriers,x.args)...)
end
# `access`, when given, tags each copy with the block access whose emitters issue it.
event_emitters(BK,access=nothing)=(
    read_global=(op,c,t)->:(push!(events,(:read,$(QuoteNode(op)),$c,$(QuoteNode(access)),k0+$(BK*t)))),
    write_shared=(op,c,b,t)->:(push!(events,(:write,$(QuoteNode(op)),$c,$b,k0+$(BK*t)))),
    load_operand=(op,p,f,slot,b)->:(push!(events,(:operand,$(QuoteNode(op)),$p,$f,$slot,$b,k0))),
    matrix_update=(p,i,j,slot)->:(push!(events,(:matrix,$p,$i,$j,$slot,k0))),
    phase_boundary=(p,slot)->:(push!(events,(:phase_end,$p,$slot,k0))))
function lowered(schedule,BK;expand=false)
    body=symbolic_barriers(MB.pipeline_body(schedule,BK,Int32,event_emitters(BK);expand))
    Core.eval(@__MODULE__,:(function(kstart,K)
        events=Any[]
        $body
        events
    end))
end
function lowered_guarded(schedule,BK)
    lowering(access)=(setup=:(push!(events,(:setup,$(QuoteNode(access))))),emitters=event_emitters(BK,access))
    body=symbolic_barriers(MB.guarded_pipeline_body(schedule,BK,Int32,lowering))
    Core.eval(@__MODULE__,:(function(kstart,K,interior)
        events=Any[]
        $body
        events
    end))
end

function cpu()
    @testset "shared ring schedules" begin
        for (N,phases,rows,columns) in [[(N,p,r,c) for N in 3:5 for p in 1:2 for (r,c) in ((1,1),(2,4))];[(3,2,4,4)]],ordered in (false,true)
            s=ring(N;phases,rows,columns,compiler_order=ordered)
            raw=ring(N;phases,rows,columns)
            copies=rows+columns
            @test MB.validate_pipeline_schedule(s)
            @test MB.pipeline_distance(s)==N-1
            @test filter(x->!(x isa MB.CompilerBoundary),s.steady)==raw.steady
            # The prologue stores tiles 0 to N-2 into buffers 0 to N-2 and publishes them at once.
            @test last(s.prologue)===MB.SharedRendezvous((MB.PublishShared{t,t}() for t in 0:N-2)...)
            @test [MB.tile_offset(x) for x in s.prologue if x isa MB.ReadGlobal]==repeat(0:N-2;inner=copies)
            @test all(x->x isa (MB.WriteShared{O,C,T,T} where {O,C,T}),filter(x->x isa MB.WriteShared,s.prologue))
            # Each tile copies tile t+N-1 into the buffer the previous rendezvous released, and
            # its one rendezvous publishes that buffer and releases the current one.
            @test filter(x->x isa Union{MB.PublishShared,MB.ReleaseShared,MB.SharedRendezvous},s.steady)==
                [MB.SharedRendezvous(MB.PublishShared{N-1,N-1}(),MB.ReleaseShared{0}())]
            @test count(x->x isa (MB.ReadGlobal{O,C,N-1} where {O,C}),raw.steady)==copies
            @test count(x->x isa (MB.WriteShared{O,C,N-1,N-1} where {O,C}),raw.steady)==copies
            @test count(x->x isa MB.MatrixUpdate,raw.steady)==phases*rows*columns
            # Every copy is fetched before the first store, the stores spread as solution 71's.
            @test findfirst(x->x isa MB.WriteShared,raw.steady)>findlast(x->x isa MB.ReadGlobal,raw.steady)
            @test all(x->x isa Union{MB.LoadOperand,MB.MatrixUpdate,MB.FinishOperandPhase},s.drain)
        end
        # Two buffers keep solution 71's cadence (pinned in reference_two_buffer_schedule.jl).
        @test MB.pipeline_distance(MB.reference_pipeline_schedule(buffers=2))==1
        @test MB.pipeline_distance(MB.reference_pipeline_schedule(buffers=1))==1
        @test_throws ArgumentError MB.reference_pipeline_schedule(buffers=0)
    end
    @testset "ring validation rejects illegal schedules" begin
        s=ring(3)
        steady=collect(s.steady)
        retarget(x,b)=x
        retarget(::MB.WriteShared{O,C,B,T},b) where {O,C,B,T}=MB.WriteShared{O,C,b,T}()
        # Storing tile t+2 into the buffer being read, or into tile t+1's, published and not released.
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;steady=map(x->retarget(x,0),steady)))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;steady=map(x->retarget(x,1),steady)))
        # A prologue filling one buffer leaves tile 1 unpublished.
        one=filter(x->!(x isa (Union{MB.ReadGlobal{O,C,1},MB.WriteShared{O,C,1,1}} where {O,C})),collect(s.prologue))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;prologue=[one[1:end-1];MB.PublishShared{0,0}()]))
        # Without the release the next tile stores into a live buffer.
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;steady=[steady[1:end-1];MB.PublishShared{2,2}()]))
        # Without the publication tile t+2 is read unpublished.
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;steady=[steady[1:end-1];MB.ReleaseShared{0}()]))
        # The drain is not guarded: it may not copy for a later tile.
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;drain=[MB.ReadGlobal{:A,0,2}();collect(s.drain)]))
        # A store before its tile's global read.
        first_write=findfirst(x->x isa MB.WriteShared,steady)
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;steady=[steady[first_write];deleteat!(copy(steady),first_write)]))
        # The same order is illegal with two buffers: tile t+2 would overwrite tile t.
        @test_throws ArgumentError MB.validate_pipeline_schedule(MB.PipelineSchedule(s.prologue,s.steady,s.drain,
            s.phases,s.rows,s.columns,s.operand_slots,2,s.copies_a,s.copies_b))
    end
    @testset "ring independent numerical dataflow" begin
        for N in 3:5,phases in (1,2),tiles in 0:2N+2,ordered in (false,true)
            rng=MersenneTwister(31N+7phases+tiles)
            schedule=ring(N;phases,compiler_order=ordered)
            K=16phases*tiles
            a=Float64.(rand(rng,-4:4,32,K)); b=Float64.(rand(rng,-4:4,K,32))
            @test simulate(schedule,a,b,tiles)==a*b
        end
        # The simulator rejects what the proof rejects: three tiles in flight in two buffers.
        s=ring(3)
        two=MB.PipelineSchedule(s.prologue,s.steady,s.drain,s.phases,s.rows,s.columns,s.operand_slots,2,s.copies_a,s.copies_b)
        @test_throws ErrorException simulate(two,ones(32,128),ones(128,32),4)
    end
    @testset "ring generated control flow" begin
        BK=16
        for N in (3,4)
            s=ring(N;phases=1,compiler_order=true)
            f=lowered(s,BK)
            copies=s.copies_a+s.copies_b
            for tiles in 0:2N+2,start in (0,48)
                events=Base.invokelatest(f,Int32(start),Int32(start+BK*tiles))
                tile(k)=(k-start)÷BK
                # Every tile is fetched and stored exactly once, none past K.
                reads=filter(x->first(x)===:read,events)
                writes=filter(x->first(x)===:write,events)
                @test sort([last(x) for x in reads])==repeat(start:BK:start+BK*tiles-1;inner=copies)
                @test sort([last(x) for x in writes])==sort([last(x) for x in reads])
                # Physical buffers rotate every tile, prologue, steady state and drain alike.
                @test all(x->x[4]==tile(x[5])%N,writes)
                operands=filter(x->first(x)===:operand,events)
                @test length(operands)==4tiles
                @test all(x->x[6]==tile(x[7])%N,operands)
                @test length(filter(x->first(x)===:matrix,events))==4tiles
                # One barrier per tile: the prologue's publication, then one per steady tile.
                @test length(filter(x->first(x)===:barrier,events))==tiles
                # A tile's stores complete before a barrier that precedes its operand loads.
                for t in 1:tiles-1
                    stored=findlast(x->first(x)===:write && x[5]==start+BK*t,events)
                    loaded=findfirst(x->first(x)===:operand && x[7]==start+BK*t,events)
                    @test any(i->first(events[i])===:barrier,stored+1:loaded-1)
                end
            end
        end
    end
    prefetchless()
end

# Tensile's PrefetchGlobalRead=0 (one tile at a time) and =2 (registers two tiles ahead of
# two shared buffers), the schedules of the Config loops without register prefetch.
whole(;phases=2,rows=2,columns=2,streamed=:B)=MB.whole_tile_schedule(;phases,rows,columns,copies_a=rows,copies_b=columns,streamed)
ahead(;phases=2,rows=2,columns=2,streamed=:B)=MB.register_ahead_schedule(;phases,rows,columns,copies_a=rows,copies_b=columns,streamed)
function prefetchless()
    @testset "schedules without register prefetch" begin
        for phases in (1,2),(rows,columns) in ((1,1),(2,4)),streamed in (:A,:B)
            s=whole(;phases,rows,columns,streamed)
            @test MB.validate_pipeline_schedule(s) && isempty(s.prologue) && s.drain==s.steady
            @test MB.pipeline_distance(s)==0 && s.operand_slots==phases
            # A phase loads the held operand, then each streamed fragment before its products.
            first_phase=collect(s.steady[findfirst(x->x isa MB.PublishShared,s.steady)+1:end])
            held=streamed===:B ? rows : columns
            @test all(x->x isa (MB.LoadOperand{O} where O),first_phase[1:held])
            @test first_phase[held+1] isa (MB.LoadOperand{streamed})
            t=ahead(;phases,rows,columns,streamed)
            @test MB.validate_pipeline_schedule(t) && MB.pipeline_distance(t)==2 && t.shared_buffers==2
            @test all(x->x isa Union{MB.LoadOperand,MB.MatrixUpdate,MB.FinishOperandPhase},t.drain)
            for tiles in 0:7
                rng=MersenneTwister(17tiles+phases)
                K=16phases*tiles
                a=Float64.(rand(rng,-4:4,16rows,K)); b=Float64.(rand(rng,-4:4,K,16columns))
                @test simulate(s,a,b,tiles)==a*b
                @test simulate(t,a,b,tiles)==a*b
            end
        end
        # A distance-0 schedule drains through its steady state, and has no prologue.
        s=whole()
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;drain=filter(x->!(x isa MB.ReadGlobal),collect(s.drain))))
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(s;prologue=[MB.PublishShared{0,0}()]))
        # Registers may hold a later tile across a tile boundary, never a value no tile stores.
        t=ahead()
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(t;steady=filter(x->!(x isa MB.WriteShared{:A,0}),collect(t.steady))))
        # Fetching three tiles ahead overwrites registers the next tile has not stored yet.
        further(x)=x
        further(::MB.ReadGlobal{O,C,2}) where {O,C}=MB.ReadGlobal{O,C,3}()
        @test_throws ArgumentError MB.validate_pipeline_schedule(with(t;steady=map(further,collect(t.steady))))
    end
    @testset "generated loops without register prefetch" begin
        BK=16
        s=whole(); copies=s.copies_a+s.copies_b
        f=lowered(s,BK)
        for tiles in 0:5,start in (0,48)
            events=Base.invokelatest(f,Int32(start),Int32(start+BK*tiles))
            reads=filter(x->first(x)===:read,events)
            @test [last(x) for x in reads]==repeat(start:BK:start+BK*tiles-1;inner=copies)
            @test length(filter(x->first(x)===:barrier,events))==2tiles
            @test length(filter(x->first(x)===:matrix,events))==8tiles
        end
        for expand in (true,false)
            t=ahead(); g=lowered(t,BK;expand)
            for tiles in 0:7,start in (0,48)
                events=Base.invokelatest(g,Int32(start),Int32(start+BK*tiles))
                tile(k)=(k-start)÷BK
                reads=filter(x->first(x)===:read,events); writes=filter(x->first(x)===:write,events)
                @test sort([last(x) for x in reads])==repeat(start:BK:start+BK*tiles-1;inner=copies)
                @test sort([last(x) for x in writes])==sort([last(x) for x in reads])
                @test all(x->x[4]==tile(x[5])%2,writes)
                @test all(x->x[6]==tile(x[7])%2,filter(x->first(x)===:operand,events))
                # The prologue's publication, then one rendezvous per tile but the last.
                @test length(filter(x->first(x)===:barrier,events))==tiles
                # Each tile's operand loads follow its stores and a barrier.
                for u in 1:tiles-1
                    stored=findlast(x->first(x)===:write && x[5]==start+BK*u,events)
                    loaded=findfirst(x->first(x)===:operand && x[7]==start+BK*u,events)
                    @test any(i->first(events[i])===:barrier,stored+1:loaded-1)
                end
            end
        end
        # Expanded buffers name every buffer as a constant.
        body=MB.pipeline_body(ahead(),BK,Int32,event_emitters(BK);expand=true)
        @test !occursin("pipeline_buffer",string(body))
        @test occursin("pipeline_buffer",string(MB.pipeline_body(ahead(),BK,Int32,event_emitters(BK))))
    end
    @testset "guarded copies: whole tiles, then the residue tile" begin
        BK=16
        s=whole(); copies=s.copies_a+s.copies_b
        f=lowered_guarded(s,BK)
        for interior in (true,false),whole_tiles in 0:3,residue in (0,5),start in (0,32)
            K=start+BK*whole_tiles+residue
            events=Base.invokelatest(f,Int32(start),Int32(K),interior)
            setups=[x[2] for x in events if first(x)===:setup]
            @test setups==[(interior ? () : (MB.Shifted(),))...,(residue>0 ? (MB.Residue(),) : ())...]
            reads=filter(x->first(x)===:read,events)
            main=interior ? MB.Interior() : MB.Shifted()
            @test [(x[4],last(x)) for x in reads]==[[(main,k) for k in start:BK:start+BK*whole_tiles-1 for _ in 1:copies];
                                                   [(MB.Residue(),start+BK*whole_tiles) for _ in 1:(residue>0 ? copies : 0)]]
            @test length(filter(x->first(x)===:barrier,events))==2*(whole_tiles+(residue>0))
        end
        @test_throws ArgumentError MB.guarded_pipeline_body(ahead(),BK,Int32,a->nothing)
    end
end

# Rings on a device: every tile count from one (fewer tiles than buffers) through two
# rotations, exact output, the public path with an explicit ranking.
function gpu(d)
    caps=Mantle.caps(d)
    ringplan(tile,KA,N)=MB.derived_plan(tile,MB.StridedOperands(),Val((:r,:k)),Float16,Float16,
        MB.PipelinePlan(;depth=N-1,store_stage=0,phases=KA,operand_slots=1,order=:tensile),MB.TraversalPlan(group=8),Val(true))
    coop=Mantle.supports(caps,Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
    flexible=Mantle.supports(caps,Mantle.MatrixShape(Float16,Float32,64,64,16,Mantle.SubgroupScope()))
    plans=!coop ? [] : !flexible ?
        [ringplan(testtile(MB.Coop,4,4,2,2,KA;facts=caps),KA,N) for (KA,N) in ((1,3),(2,3),(1,4))] :
        [ringplan(testtile(AT,1,1,2,2,KA;facts=caps),KA,N)
         for (AT,KA,N) in ((MB.Cooperative{64,64,16},1,3),(MB.Cooperative{64,64,16},1,4),(MB.Cooperative{32,32,16},2,3))]
    plans=filter(p->fits(p,caps),plans)
    @testset "shared ring kernels" begin
        @test coop <= !isempty(plans)
        for p in plans,tiles in (1,2,3,4,5,9)
            tile=MB.plan_tile(p)
            M,N,K=2MB.bm(tile),3MB.bn(tile),tiles*MB.bk(tile)
            Ah=rand(Float16,M,K).-Float16(0.5); Bh=rand(Float16,K,N).-Float16(0.5)
            A=Mantle.devicearray(d,Ah); B=Mantle.devicearray(d,Bh); C=Mantle.devicearray(d,fill(NaN32,M,N))
            MB.gemm!(C,A,B;ranking=(MB.ExecutionChoice(p,1),)); KI.synchronize(d)
            @test Array(C)≈Float32.(Ah)*Float32.(Bh) rtol=1e-5
        end
    end
end
end
