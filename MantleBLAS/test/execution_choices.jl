module ExecutionChoiceTests
using Test, MantleBLAS, Mantle, LinearAlgebra
import KernelInterface as KI
import MantleBLAS as MB

function cpu()
    caps = Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
    cfg = MB.Config{MB.Coop,2,2,2,2,2,(0,1),true,4,Int32,MB.Pipeline{1,true,true}}
    guard = MB.guardedconfig(cfg)
    one = ExecutionChoice(cfg,1)
    two = ExecutionChoice(cfg,2)
    select(ranking;kw...) = MB.chooseexecution(caps,512,512,512,Float16,Float16;ranking,kw...)
    @testset "execution choice selection" begin
        @test_throws ArgumentError ExecutionChoice(cfg,0)
        @test_throws ArgumentError ExecutionChoice(cfg,-1)
        @test MB.splitsfor(cfg,caps,512,512,512) == 2
        @test select((cfg,)).splits == 2
        @test select((one,)) == one
        @test select((two,one)) == two
        @test MB.choose(caps,512,512,512,Float16,Float16;ranking=(one,)) === cfg
        @test select((one,);layouts=(:k,:r)) == one
        @test select((one,two);guarded_output=true) == two
        @test !MB.executionlegal(one,caps,513,512,512,Float16,Float16,false)
        @test !MB.executionlegal(one,caps,512,512,512,Float32,Float32,false)
        tight = Mantle.DeviceCaps(caps;sharedbudget=MB.smem_bytes(cfg)-1)
        @test !MB.executionlegal(one,tight,512,512,512,Float16,Float16,false)
        narrow = Mantle.DeviceCaps(caps;workgrouplimit=MB.wgsize(cfg)-1)
        @test !MB.executionlegal(one,narrow,512,512,512,Float16,Float16,false)
        buffered = MB.Config{MB.Coop,2,2,2,2,2,(2,2),true,4,Int32,2}
        @test !MB.executionlegal(ExecutionChoice(buffered,2),caps,512,512,512,Float16,Float16,false)
        @test select((ExecutionChoice(buffered,2),one)) == one
        ragged = MB.chooseexecution(caps,513,512,512,Float16,Float16;
            ranking=(one,ExecutionChoice(guard,1)))
        @test ragged == ExecutionChoice(guard,1)
    end
    @testset "execution choice tuning pool" begin
        choices = MB.tuningchoices((cfg,),caps,512,512,512,Float16,Float16)
        @test Set(choices) == Set((one,two))
        @test MB.tuningchoices((one,),caps,512,512,512,Float16,Float16) == [one]
        both = MB.tuningchoices((cfg,guard),caps,512,512,512,Float16,Float16)
        @test Set(c.config for c in both) == Set((cfg,guard))
        @test length(both) == 4
        guarded = MB.tuningchoices((cfg,guard),caps,512,512,512,Float16,Float16;guarded_output=true)
        @test one ∉ guarded
        @test two in guarded
        @test ExecutionChoice(guard,1) in guarded
        @test length(guarded) == 3
        @test isempty(MB.tuningchoices((one,),caps,512,512,512,Float16,Float16;guarded_output=true))
        @test length(MB.tuningchoices((cfg,),caps,2048,2048,512,Float16,Float16)) == 1
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    cooperative = MB.supported(MB.Coop,caps,Float16,Float16)
    cfg = cooperative ?
        MB.Config{MB.Coop,2,2,2,2,2,(0,1),true,4,Int32,MB.Pipeline{1,true,true}} :
        MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),true,8,Int32,1}
    T = cooperative ? Float16 : Float32
    MB.fitsdevice(cfg,caps,T) || return
    @testset "measured split choices" begin
        ah = rand(T,512,512) .- T(.5); bh = rand(T,512,512) .- T(.5)
        A = KI.allocate(d,T,size(ah));copyto!(A,ah)
        B = KI.allocate(d,T,size(bh));copyto!(B,bh)
        C = KI.allocate(d,Float32,(512,512));fill!(C,7f0)
        result = tune(C,A,B;configs=(cfg,ExecutionChoice(cfg,2)),rounds=1,target_seconds=.001,verbose=false)
        @test all(==(7f0),Array(C))
        @test Array(A) == ah && Array(B) == bh
        @test Set(c.splits for c in result.ranking) == Set((1,2,MB.splitsfor(cfg,caps,512,512,512)))
        @test issorted(result.seconds[2:end]) && all(>(0),result.seconds)
        selected = MB.chooseexecution(caps,512,512,512,T,T;Tc=Float32,ranking=result.ranking)
        @test selected == first(result.ranking)
        P = Mantle.splitscratch(C,512,512,2)
        main = MB.launch(cfg,C,A,B;splits=2,partials=P)
        reduction = MB.reduce_launch(C,P)
        @test main.group == MB.wgsize(cfg)
        @test reduction.group == 256
        ref = Float32.(ah)*Float32.(bh)
        for choice in result.ranking
            fill!(C,7f0)
            gemm!(C,A,B;ranking=(choice,));KI.synchronize(d)
            @test Array(C) ≈ ref rtol=2e-5
        end
        # Reuse an unsplit exact ranking with beta: it must safely skip an
        # incompatible entry, while the explicit split entry remains legal.
        fill!(C,7f0)
        gemm!(C,A,B;β=.5f0,ranking=(ExecutionChoice(cfg,1),ExecutionChoice(cfg,2)))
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
        pool = (cfg,MB.guardedconfig(cfg))
        result = tune(C,A,B;configs=pool,rounds=1,target_seconds=.001,verbose=false)
        @test all(==(7f0),Array(parentC))
        @test all(c -> MB.executionlegal(c,caps,128,128,128,T,T,true),result.ranking)
        @test any(c -> !MB.isexact(c.config),result.ranking)
        gemm!(C,A,B;ranking=result.ranking);KI.synchronize(d)
        got = Array(parentC)
        @test got[1] == got[end] == 7f0
        @test reshape(got[2:end-1],128,128) ≈ Float32.(ah)*Float32.(bh) rtol=2e-5
        # Explicit lists must measure both guarded and exact choices when legal.
        dense = KI.allocate(d,Float32,(128,128));fill!(dense,7f0)
        mixed = tune(dense,A,B;configs=(ExecutionChoice(cfg,1),ExecutionChoice(MB.guardedconfig(cfg),1)),
            rounds=1,target_seconds=.001,verbose=false)
        @test Set(c.config for c in mixed.ranking) == Set(pool)
        @test all(==(7f0),Array(dense))
    end
end
end
