module PlanTests
using Test, LinearAlgebra, Random
import KernelInterface as KI
import MantleBLAS as B
import MantleBLAS as MB
using Mantle
struct PlanSmokeDevice <: Mantle.Device end
struct PlanSmokeAllocation <: Exception end
Mantle.caps(::PlanSmokeDevice)=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
KI.allocate(::PlanSmokeDevice,::Type{T},dims::Tuple) where T = throw(PlanSmokeAllocation())
function cpu()
    @testset "GEMM plan lowering contracts" begin
        cfg=B.Config{B.Coop,4,4,2,2,1,(0,1),true,2,Int32,B.Pipeline{1,true,true}}
        p=B.GemmPlan(cfg); q=B.GemmPlan(cfg;copy_order=(:k,:r))
        @test B.validate_plan(p)
        @test B.validate_plan(q)
        @test B.validated_plan(Val(p))
        @test p.copy_a.map(1,0,0)!=q.copy_a.map(1,0,0)
        @test p.copy_b.map(1,0,0)!=q.copy_b.map(1,0,0)
        @test isbitstype(typeof(p))
        @test B.plan_config(p)===cfg
        @test B.plan_copy_access_static(Val(p.copy_a),(1,128),16,1,Float16)==(true,true)
        @test B.plan_copy_access_static(Val(p.copy_a),(1,128),16,2,Float16)==(false,true)
        @test !first(B.plan_copy_access_static(Val(p.copy_a),(128,1),16,1,Float16))
        @test !last(B.plan_copy_access_static(Val(p.copy_a),(1,1<<30),16,1,Float16))
        @test B.plan_address_legal(Int64,(65536,65536),1,(1,65536),2)
        @test !B.plan_address_legal(Int32,(65536,65536),1,(1,65536),2)
        # Narrow A/B alone does not establish legality of a large output plane.
        @test B.plan_address_legal(Int32,(65536,16),1,(1,65536),2)
        @test B.plan_address_legal(Int32,(16,65536),1,(1,16),2)
        @test !B.plan_address_legal(Int32,(65536,65536),1,(1,65536),1)
        @test B.plan_address_legal(Int32,(128,128),1,(1,128),2)
        @test !B.plan_address_legal(Int64,(128,128),1,(1,-128),2)
        @test Mantle.address_index_type(Mantle.Device)==Int32
        for depth in (16,32)
            ref=B.reference_plan(;depth,stagger=depth==32 ? 32 : 0)
            @test B.pipeline_params(ref.pipeline).phases==depth÷16
            @test B.pipeline_params(ref.pipeline).operand_slots==1
            @test B.matrix_params(ref.matrix).orientation===:transpose_product
            cmap=B.matrix_params(ref.matrix).ownership[3]
            @test all(cmap(t,v,i+4j)==(64*((t÷32)&1)+4*(t&15)+i,
                32*(t÷64)+4v+2*((t%32)÷16)+(j%2)+64*(j÷2))
                for t in 0:127,v in 0:7,i in 0:3,j in 0:3)
            @test length(Set(cmap(t,v,f) for t in 0:127,v in 0:7,f in 0:15))==128*128
            @test B.validate_copy(ref.copy_a;runtime_strides=(1,128))
            @test B.validate_copy(ref.copy_b;runtime_strides=(depth,1))
            @test_throws B.UnsupportedPlan B.validate_plan(ref)
        end
        @test_throws B.UnsupportedPlan B.reference_plan(buffers=2)
        badsource=B.compose_layout(B.BlockPad(128*16,8),p.copy_a.source)
        bad=B.CopyPlan(p.copy_a.map,badsource,p.copy_a.destination;width=8,alignment_bytes=16)
        @test_throws B.UnsupportedPlan B.validate_plan(B.GemmPlan(cfg,bad,p.copy_b))
        # Exercise the maintained GPU helper's host setup without allocating or
        # submitting GPU work. In particular, its local B operand must not shadow
        # the module namespace used by fitsdevice/plan construction.
        @test_throws PlanSmokeAllocation checkcase(PlanSmokeDevice(),cfg,(1,1,1))
    end
end

# Maintained per-device checks, migrated from the validated compiler-plan experiment.
function devicecopy(d,x)
    a=KI.allocate(d,eltype(x),size(x)); copyto!(a,x); a
end

function checkcase(d,cfg,shape; input=Float16,output=Float32,ta=false,tb=false,
                   α=1f0,β=0f0,bias=false,epi=identity,offset=false,splits=1)
    M,N,K=shape
    if !MB.fitsdevice(cfg,Mantle.caps(d),input)
        @test_skip MB.fitsdevice(cfg,Mantle.caps(d),input)
        return nothing
    end
    @test MB.fitsdevice(cfg,Mantle.caps(d),input)
    rng=MersenneTwister(1000+M+N+K)
    ah=input.(rand(rng,Float32,M,K).-0.5f0)
    bh=input.(rand(rng,Float32,K,N).-0.5f0)
    ch=output.(rand(rng,Float32,M,N).-0.5f0)
    bias_h=bias ? rand(rng,Float32,M).-0.5f0 : zeros(Float32,M)
    araw=devicecopy(d,ta ? permutedims(ah) : ah)
    braw=devicecopy(d,tb ? permutedims(bh) : bh)
    A=ta ? transpose(araw) : araw; B=tb ? transpose(braw) : braw
    bias_d=bias ? devicecopy(d,bias_h) : nothing
    storage=KI.allocate(d,output,(M*N+2,)); fill!(storage,output(-7))
    C=offset ? reshape(view(storage,2:M*N+1),M,N) : KI.allocate(d,output,(M,N))
    reference=epi.(α.*(Float32.(ah)*Float32.(bh)).+β.*Float32.(ch).+bias_h)
    plans=(cfg,MB.GemmPlan(cfg;input_types=(input,input)),
           MB.GemmPlan(cfg;input_types=(input,input),copy_order=(:k,:r)))
    results=Matrix{output}[]
    for candidate in plans
        copyto!(C,ch)
        launch=if splits==1
            MB.launch(candidate,C,A,B;α,β,bias=bias_d,epi,static=false)
        else
            P=MB.partials(d,M,N,splits)
            main=MB.launch(candidate,C,A,B;splits,partials=P,static=false)
            reduction=MB.reduce_launch(C,P;α,β,bias=bias_d,epi)
            Mantle.runlaunches!(d,(main,reduction))
            nothing
        end
        launch===nothing || Mantle.runlaunches!(d,(launch,))
        KI.synchronize(d)
        got=Array(C)
        tolerance=output===Float16 ? 0.0015 : 3e-5
        @test isapprox(Float32.(got),reference;rtol=tolerance,atol=2e-5)
        offset && (@test Array(storage)[[1,end]]==[output(-7),output(-7)])
        push!(results,got)
    end
    # Identical math/fragment order should preserve bits when only copy ownership changes.
    @test results[1]==results[2]==results[3]
    @test Array(araw)==(ta ? permutedims(ah) : ah)
    @test Array(braw)==(tb ? permutedims(bh) : bh)
end

function gpu(d)
    cooperative=MB.supported(MB.Coop,Mantle.caps(d),Float16,Float16)
    @testset "Compiler plan backend $(typeof(d))" begin
        if cooperative
            cfg=MB.Config{MB.Coop,4,4,2,2,1,(0,1),true,2,Int32,MB.Pipeline{1,true,true}}
            @testset "exact/transposed $ta $tb" for ta in (false,true),tb in (false,true)
                checkcase(d,cfg,(128,128,64);ta,tb,output=Float16,α=1.25f0,bias=true)
            end
            guarded=MB.guardedconfig(cfg)
            @testset "ragged/misaligned $ta $tb" for ta in (false,true),tb in (false,true)
                checkcase(d,guarded,(137,131,35);ta,tb,α=.75f0,β=.25f0,bias=true,epi=abs,offset=true)
            end
            @testset "splitK" begin
                checkcase(d,cfg,(128,128,128);splits=2,α=.75f0,β=.25f0,bias=true)
            end
            @testset "zeroK" begin
                checkcase(d,guarded,(137,131,0);β=.25f0,bias=true,epi=abs,offset=true)
            end
            double=MB.Config{MB.Coop,4,4,2,2,1,(0,1),true,2,Int32,MB.Pipeline{2,true,false}}
            @testset "double buffer" begin
                checkcase(d,double,(128,128,64))
            end
        end
        fma=MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1}
        @testset "FMA guarded" begin
            checkcase(d,fma,(71,67,35);input=Float32,α=.75f0,β=.25f0,bias=true,offset=true)
        end
    end
    nothing
end
end
