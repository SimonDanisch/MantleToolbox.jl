module ExecutionChoiceTests
using Test, MantleBLAS, Mantle, LinearAlgebra
import KernelInterface as KI
import MantleBLAS as MB
using ..TestSupport

function cpu()
    caps = Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
    d = RecordedDevice(caps)
    plan = testplan(testtile(MB.Coop,2,2,2,2,2; facts=caps), caps; stages=(1,1))
    guard = testplan(testtile(MB.Coop,2,2,2,2,2; exact=false, facts=caps), caps)
    one = ExecutionChoice(plan,1)
    two = ExecutionChoice(plan,2)
    A = RecordedMatrix{Float16}((512,512)); B = RecordedMatrix{Float16}((512,512)); C = RecordedMatrix{Float32}((512,512))
    select(ranking; c=C, a=A, b=B, β=0f0, shape=(512,512,512)) = MB.selectexecution(d,c,a,b,shape...;β,ranking)
    @testset "execution choice selection" begin
        @test_throws ArgumentError ExecutionChoice(plan,0)
        @test_throws ArgumentError ExecutionChoice(plan,-1)
        @test MB.splitsfor(plan,caps,512,512,512) == 2
        # A bare plan in a ranking runs unsplit; a choice keeps its split count.
        @test select((plan,)).splits == 1
        @test select((one,)) == one
        @test select((two,one)) == two
        # β reads C, which an unsplit exact opaque matrix tile's direct stores cannot.
        @test select((one,two); β=0.5f0) == two
        refusal(choice, a, b, c; β=0f0, facts=caps) = MB.plan_refusal(choice.config,c,a,b,choice.splits,facts,β)
        @test refusal(one, A, B, C) === nothing
        @test refusal(one, RecordedMatrix{Float16}((513,512)), B, RecordedMatrix{Float32}((513,512))) !== nothing
        @test refusal(one, RecordedMatrix{Float32}((512,512)), RecordedMatrix{Float32}((512,512)), C) !== nothing
        @test refusal(one, A, B, C; facts=Mantle.DeviceCaps(caps;sharedbudget=MB.shared_bytes(plan)-1)) !== nothing
        @test refusal(one, A, B, C; facts=Mantle.DeviceCaps(caps;workgrouplimit=MB.wgsize(MB.plan_tile(plan))-1)) !== nothing
        buffered = testplan(testtile(MB.Coop,2,2,2,2,2; facts=caps), caps; stages=(1,0))
        @test MB.plan_buffers(buffered) == 2
        @test refusal(ExecutionChoice(buffered,2), A, B, C) !== nothing
        @test select((ExecutionChoice(buffered,2),one)) == one
        ragged = select((one,ExecutionChoice(guard,1)); a=RecordedMatrix{Float16}((513,512)), c=RecordedMatrix{Float32}((513,512)),
                        shape=(513,512,512))
        @test ragged == ExecutionChoice(guard,1)
    end
    @testset "execution choice tuning pool" begin
        pool(available; c=C, shape=(512,512,512)) =
            MB.tuningchoices(available,d,c,RecordedMatrix{Float16}((shape[1],shape[3])),RecordedMatrix{Float16}((shape[3],shape[2])),shape...)
        @test Set(pool((plan,))) == Set((one,two))
        @test pool((one,)) == [one]
        both = pool((plan,guard))
        @test Set(c.config for c in both) == Set((plan,guard))
        @test length(both) == 4
        # An output past a 16-byte column alignment takes edge stores.
        offset = RecordedMatrix{Float32}((512,512); offset=2)
        guarded = pool((plan,guard); c=offset)
        @test one ∉ guarded
        @test two in guarded
        @test ExecutionChoice(guard,1) in guarded
        @test length(guarded) == 3
        @test isempty(pool((one,); c=offset))
        @test length(pool((plan,); c=RecordedMatrix{Float32}((2048,2048)), shape=(2048,2048,512))) == 1
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    cooperative = Mantle.supports(caps, Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
    tile = cooperative ? testtile(MB.Coop,2,2,2,2,2; facts=caps) : testtile(MB.register_atom(MB.register_lanes(caps)),2,2,2,2,16; facts=caps)
    plan = testplan(tile, caps; stages=(1,1))
    T = cooperative ? Float16 : Float32
    fits(plan, caps) || return
    @testset "measured split choices" begin
        ah = rand(T,512,512) .- T(.5); bh = rand(T,512,512) .- T(.5)
        A = KI.allocate(d,T,size(ah));copyto!(A,ah)
        B = KI.allocate(d,T,size(bh));copyto!(B,bh)
        C = KI.allocate(d,Float32,(512,512));fill!(C,7f0)
        result = tune(C,A,B;configs=(plan,ExecutionChoice(plan,2)),rounds=1,target_seconds=.001,verbose=false)
        @test all(==(7f0),Array(C))
        @test Array(A) == ah && Array(B) == bh
        @test Set(c.splits for c in result.ranking) == Set((1,2,MB.splitsfor(plan,caps,512,512,512)))
        @test issorted(result.seconds[2:end]) && all(>(0),result.seconds)
        @test MB.selectexecution(d,C,A,B,512,512,512;ranking=result.ranking) == first(result.ranking)
        P = Mantle.splitscratch(C,512,512,2)
        main = MB.launch(plan,C,A,B;splits=2,partials=P)
        reduction = MB.reduce_launch(C,P)
        @test main.group == MB.wgsize(MB.plan_tile(plan))
        @test reduction.group == 256
        ref = Float32.(ah)*Float32.(bh)
        for choice in result.ranking
            fill!(C,7f0)
            gemm!(C,A,B;ranking=(choice,));KI.synchronize(d)
            @test Array(C) ≈ ref rtol=2e-5
        end
        # Reuse an unsplit exact ranking with beta: an entry the operation refuses is
        # skipped, the explicit split entry runs.
        fill!(C,7f0)
        gemm!(C,A,B;β=.5f0,ranking=(ExecutionChoice(plan,1),ExecutionChoice(plan,2)))
        KI.synchronize(d)
        @test Array(C) ≈ ref .+ 3.5f0 rtol=2e-5
    end
    @testset "offset output tuning and guarded candidates" begin
        ah = rand(T,128,128) .- T(.5);bh = rand(T,128,128) .- T(.5)
        A = KI.allocate(d,T,size(ah));copyto!(A,ah)
        B = KI.allocate(d,T,size(bh));copyto!(B,bh)
        parentC = KI.allocate(d,Float32,(128*128+2,));fill!(parentC,7f0)
        C = reshape(view(parentC,2:128*128+1),128,128)
        @test MB.guardedoutput(Mantle.gemmstrides(C))
        guard = testplan(MB.guardedtile(MB.plan_tile(plan)), caps)
        pool = (plan,guard)
        result = tune(C,A,B;configs=pool,rounds=1,target_seconds=.001,verbose=false)
        @test all(==(7f0),Array(parentC))
        @test all(c -> MB.plan_refusal(c.config,C,A,B,c.splits,caps,0f0) === nothing,result.ranking)
        @test any(c -> !MB.isexact(MB.plan_tile(c.config)),result.ranking)
        gemm!(C,A,B;ranking=result.ranking);KI.synchronize(d)
        got = Array(parentC)
        @test got[1] == got[end] == 7f0
        @test reshape(got[2:end-1],128,128) ≈ Float32.(ah)*Float32.(bh) rtol=2e-5
        # Explicit lists measure both guarded and exact choices where legal.
        dense = KI.allocate(d,Float32,(128,128));fill!(dense,7f0)
        mixed = tune(dense,A,B;configs=(ExecutionChoice(plan,1),ExecutionChoice(guard,1)),
            rounds=1,target_seconds=.001,verbose=false)
        @test Set(c.config for c in mixed.ranking) == Set(pool)
        @test all(==(7f0),Array(dense))
    end
end
end
