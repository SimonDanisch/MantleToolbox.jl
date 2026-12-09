module TuningCacheTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
const MB = MantleBLAS
using ..TestSupport

mutable struct ProbeDevice <: Mantle.Device
    caps::Mantle.DeviceCaps
end
Mantle.caps(d::ProbeDevice) = d.caps
struct ProbeMatrix{T} <: AbstractMatrix{T}
    dims::Tuple{Int,Int}
    offset::Int
    strides::Tuple{Int,Int}
    alignment::Int
end
Base.size(a::ProbeMatrix) = a.dims
Mantle.gemmstrides(a::ProbeMatrix) = (a,a.offset,a.strides...)
Mantle.basealignment(a::ProbeMatrix) = a.alignment

function cpu()
    d = ProbeDevice(Mantle.DeviceCaps(false,0,32,32,49152,1024,8,32))
    other = ProbeDevice(d.caps)
    a = ProbeMatrix{Float32}((128,128),1,(1,128),16)
    plan = testplan(testtile(MB.register_atom(32),2,2,2,2,16; facts=d.caps), d.caps)
    winner = ExecutionChoice(plan,2)
    key = MB.measuredkey(d,a,a,a,128,128,128)
    @testset "installed measured choices" begin
        clear_tuning!()
        fallback = MB.selectexecution(d,a,a,a,128,128,128)
        @test fallback != winner
        @test MB.measuredchoice(d,a,a,a,128,128,128) === nothing
        MB.installchoice!(d,a,a,a,128,128,128,winner)
        # The installed entry is the choice with its host proof: equal to the plain choice.
        installed = MB.selectexecution(d,a,a,a,128,128,128)
        @test installed == winner && installed.prepared isa MB.PreparedPlan
        # tune's reference stays the untuned choice while another one is installed.
        @test MB.derivedexecution(d,a,a,a) == fallback
        @test MB.measuredchoice(other,a,a,a,128,128,128) === nothing
        @test d !== other && !isequal(d,other)
        @test MB.TUNED.devices isa WeakKeyDict
        @test MB.selectexecution(d,a,a,a,128,128,128;ranking=(fallback,)) == fallback
        for kwargs in ((;α=2f0),(;β=1f0),(;bias=zeros(Float32,128)),(;epi=abs))
            @test MB.selectexecution(d,a,a,a,128,128,128;kwargs...) != winner
        end
        for changed in (ProbeMatrix{Float32}((128,128),2,(1,128),16),
                        ProbeMatrix{Float32}((128,128),1,(1,256),16),
                        ProbeMatrix{Float32}((128,128),1,(128,1),16),
                        ProbeMatrix{Float32}((128,128),1,(1,128),4))
            @test MB.measuredchoice(d,a,changed,a,128,128,128) === nothing
            @test MB.measuredchoice(d,changed,a,a,128,128,128) === nothing
        end
        d.caps = Mantle.DeviceCaps(d.caps;cores=16)
        @test MB.measuredchoice(d,a,a,a,128,128,128) === nothing
        d.caps = other.caps
        @test MB.measuredchoice(d,a,a,a,128,128,128) == winner
        # Invalid choices cannot replace the immutable validated entry.
        ring = testplan(MB.plan_tile(plan), d.caps; stages=(1,0))
        @test MB.plan_buffers(ring) == 2
        @test_throws ArgumentError MB.installchoice!(d,a,a,a,128,128,128,ExecutionChoice(ring,2))
        @test MB.measuredchoice(d,a,a,a,128,128,128) == winner
        clear_tuning!(other)
        @test MB.measuredchoice(d,a,a,a,128,128,128) == winner
        clear_tuning!(d)
        @test MB.selectexecution(d,a,a,a,128,128,128) == fallback
        MB.installchoice!(d,a,a,a,128,128,128,winner)
        clear_tuning!()
        @test isempty(MB.TUNED.devices)
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    cooperative = Mantle.supports(caps,Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
    tile = cooperative ? testtile(MB.Coop,2,2,2,2,2; facts=caps) : testtile(MB.register_atom(MB.register_lanes(caps)),1,1,2,2,16; facts=caps)
    plan = testplan(tile, caps)
    T = cooperative ? Float16 : Float32
    ah,bh = rand(T,128,128).-T(.5),rand(T,128,128).-T(.5)
    A=KI.allocate(d,T,size(ah));copyto!(A,ah)
    B=KI.allocate(d,T,size(bh));copyto!(B,bh)
    C=KI.allocate(d,Float32,(128,128));fill!(C,7f0)
    exact = ExecutionChoice(plan,2)
    @testset "explicit tune installation and public reuse" begin
        clear_tuning!(d)
        prior=MB.selectexecution(d,C,A,B,128,128,128)
        result=tune(C,A,B;configs=(exact,),rounds=1,target_seconds=.001,cache=true,verbose=false)
        @test only(result.ranking) == exact
        @test all(==(7f0),Array(C)) && Array(A)==ah && Array(B)==bh
        @test MB.selectexecution(d,C,A,B,128,128,128) == exact
        @test MB.selectexecution(d,C,A,B,128,128,128;ranking=(prior,)) == prior
        gemm!(C,A,B);KI.synchronize(d)
        @test Array(C) ≈ Float32.(ah)*Float32.(bh) rtol=2e-5
        @test Array(A)==ah && Array(B)==bh
        clear_tuning!(d)
        @test MB.selectexecution(d,C,A,B,128,128,128) == prior
        tune(C,A,B;configs=(exact,),rounds=1,target_seconds=.001,verbose=false)
        @test MB.measuredchoice(d,C,A,B,128,128,128) === nothing
    end
end
end
