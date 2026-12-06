module ReferencePipelineKernelTests
using Test, LinearAlgebra, Random, Mantle, MantleBLAS
import Shaders
import KernelInterface as KI
const MB=MantleBLAS

function devicecopy(d,x)
    a=KI.allocate(d,eltype(x),size(x));copyto!(a,x);a
end
function check(d,plan,M,N,K;ta=false,tb=false,output=Float32,splits=1)
    rng=MersenneTwister(3100+M+N+K)
    ah=Float16.(rand(rng,Float32,M,K).-0.5f0)
    bh=Float16.(rand(rng,Float32,K,N).-0.5f0)
    ch=output.(rand(rng,Float32,M,N).-0.5f0)
    bias=rand(rng,Float32,M).-0.5f0
    ar=devicecopy(d,ta ? permutedims(ah) : ah)
    br=devicecopy(d,tb ? permutedims(bh) : bh)
    A=ta ? transpose(ar) : ar;B=tb ? transpose(br) : br
    # An offset output tests the mapped store's alignment fallback and exact
    # sentinel preservation while all arithmetic tiles remain complete.
    storage=KI.allocate(d,output,(M*N+2,));fill!(storage,output(-7))
    C=reshape(view(storage,2:M*N+1),M,N);copyto!(C,ch)
    bias_d=devicecopy(d,bias)
    α=.75f0;β=.25f0
    if splits==1
        main=MB.launch(plan,C,A,B;α,β,bias=bias_d,epi=abs,static=false,workgroup_bound=128)
        Mantle.runlaunches!(d,(main,))
    else
        partial=MB.partials(d,M,N,splits)
        main=MB.launch(plan,C,A,B;splits,partials=partial,static=false,workgroup_bound=128)
        reduction=MB.reduce_launch(C,partial;α,β,bias=bias_d,epi=abs)
        Mantle.runlaunches!(d,(main,reduction))
    end
    KI.synchronize(d)
    reference=abs.(output.(α.*(Float32.(ah)*Float32.(bh)).+β.*Float32.(ch).+bias))
    @test isapprox(Float32.(Array(C)),Float32.(reference);rtol=output===Float16 ? .0015 : 3e-5,atol=2e-5)
    @test Array(storage)[[1,end]]==[output(-7),output(-7)]
    @test Array(ar)==(ta ? permutedims(ah) : ah)
    @test Array(br)==(tb ? permutedims(bh) : bh)
end

# The suite uses both the 128-thread main kernel and a 256-thread split reduction.
function supported(d)
    plan=MB.reference_plan(depth=32,stagger=0)
    cfg=MB.plan_config(plan);caps=Mantle.caps(d)
    shape=Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope())
    MB.supported(MB.Coop,caps,Float16,Float16) &&
        Shaders.supports_coopmat_mapped(d,shape) &&
        Shaders.supports_compiler_phase_boundary(d) &&
        Mantle.supports_workgroup_bound(d) &&
        MB.wgsize(cfg)<=128<=caps.workgrouplimit && caps.workgrouplimit>=256 &&
        MB.recipe_shared_bytes(plan)<=caps.sharedbudget
end

function gpu(d)
    @test Shaders.supports_compiler_phase_boundary(d)
    plan=MB.reference_plan(depth=32,stagger=0)
    @test MB.validate_plan(plan)
    @testset "Reference K32 bounded pipeline" begin
        @testset "K=$K transpose=$ta/$tb" for K in (0,32,64,96),ta in (false,true),tb in (false,true)
            check(d,plan,128,128,K;ta,tb)
        end
        @testset "multiple output tiles and half output" begin
            check(d,plan,256,256,96;output=Float16)
        end
        @testset "split starts, short drain and empty split" begin
            check(d,plan,128,128,96;splits=2)
            check(d,plan,128,128,64;splits=3)
        end
    end
    nothing
end
end
