module PlanSelectionTests
using Test, Mantle, MantleBLAS
import Shaders
import KernelInterface as KI
import MantleBLAS as B
using ..TestSupport

mutable struct ProbeDevice <: Mantle.Device
    limits::Mantle.DeviceCaps
    size_reads::Int
    launches::Any
end
Mantle.caps(d::ProbeDevice)=d.limits
Mantle.devicename(::ProbeDevice)="probe device"
struct ProbeArray{T,N} <: AbstractArray{T,N}
    dims::NTuple{N,Int}
    steps::NTuple{N,Int}
    offset::Int
    alignment::Int
    device::ProbeDevice
end
function probe(::Type{T},dims,d;steps=ntuple(i->prod(dims[1:i-1]),length(dims)),offset=1,alignment=16) where T
    ProbeArray{T,length(dims)}(dims,steps,offset,alignment,d)
end
Base.size(a::ProbeArray)=(a.device.size_reads+=1;a.dims)
Base.getindex(::ProbeArray,args...)=error("host selection tests must not read operand data")
Mantle.gemmstrides(a::ProbeArray{T,2}) where T=(a,a.offset,a.steps...)
Mantle.basealignment(a::ProbeArray)=a.alignment
Mantle.KernelAbstractions.get_backend(a::ProbeArray)=a.device
KI.allocate(d::ProbeDevice,::Type{T},dims::Tuple) where T=probe(T,dims,d)
B.launch!(d::ProbeDevice,launches::Union{Tuple,AbstractVector})=(d.launches=launches;nothing)

"Facts with mapped matrices and a scheduling barrier (ROCm's), or opaque ones (Vulkan's)."
facts(; mapped=true, barrier=mapped, address=Int64) = Mantle.DeviceCaps(Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32);
    mapped_matrix=mapped, scheduling_barrier=barrier, address_index=address)

function cpu()
    d=ProbeDevice(facts(),0,nothing)
    a=probe(Float16,(128,64),d);b=probe(Float16,(64,128),d);c=probe(Float32,(128,128),d)
    p=knownplan(depth=16,stagger=0)
    choice=ExecutionChoice(p,1)
    opaque=testplan(testtile(B.Coop,4,4,2,2,1;facts=facts(mapped=false)),(1,1,1))
    fallback=ExecutionChoice(opaque,1)
    @testset "explicit plans in public selection" begin
        clear_tuning!()
        selected=B.selectexecution(d,c,a,b,128,128,64;ranking=(choice,))
        @test selected.config===p
        @test selected==choice && isequal(selected,choice) && hash(selected)==hash(choice)
        @test selected.splits==1
        @test selected.prepared isa B.PreparedPlan
        @test isbitstype(typeof(selected.prepared))
        expected=B.launch(p,c,a,b;α=.75f0,β=.25f0,epi=abs)
        gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(choice,))
        actual=only(d.launches)
        @test typeof(actual.kern)===typeof(expected.kern)
        @test actual.args===expected.args
        @test (actual.ndrange,actual.group)==(expected.ndrange,expected.group)
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(fallback,choice))==fallback
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(p,)).config===p
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=Iterators.Stateful((choice,)))==choice
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=Iterators.Stateful((fallback,)))==fallback
        changed=probe(Float16,(128,64),d;offset=2)
        shifted=B.selectexecution(d,c,changed,b,128,128,64;ranking=(choice,))
        @test shifted.config===p && typeof(shifted.prepared)!==typeof(selected.prepared)
        bad=probe(Float16,(128,64),d;steps=(1,-128))
        @test B.prepare_execution(choice,d,c,bad,b)===nothing
        @test B.prepare_execution(choice,d,probe(Float64,(128,128),d),a,b)===nothing
        # A device without mapped matrices refuses the mapped plan and runs the next entry.
        d.limits=facts(mapped=false)
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(choice,fallback))==fallback
        # Without a scheduling barrier a mapped device still runs the one-slot plans: the
        # order their schedule states is the device compiler's to keep.
        d.limits=facts(barrier=false)
        bounded=ExecutionChoice(knownplan(depth=32,stagger=0),1)
        @test B.prepare_execution(bounded,d,c,a,b)!==nothing
        d.limits=facts()
        staggered=ExecutionChoice(knownplan(depth=32),2)
        @test B.prepare_execution(staggered,d,c,a,b)===nothing
        split=ExecutionChoice(p,2)
        gemm!(c,a,b;ranking=(split,))
        @test length(d.launches)==2
        @test first(d.launches).group==128 && last(d.launches).group==256
        partials = first(d.launches).args[1]
        @test size(partials) == (128, 128, 2)
        @test last(d.launches).args[2] === partials
        @test Set(B.tuningchoices((fallback,choice),d,c,a,b,128,128,64))==Set((fallback,choice))
        d.limits=facts(mapped=false)
        @test B.tuningchoices((choice,fallback),d,c,a,b,128,128,64)==[fallback]
        d.limits=facts()
        scalar=testplan(testtile(B.register_atom(64),2,2,2,2,16;exact=false,facts=facts()),facts();layouts=(:k,:k))
        sa=probe(Float32,(71,35),d);sb=probe(Float32,(35,67),d);sc=probe(Float32,(71,67),d)
        scalar_choice=ExecutionChoice(scalar,1)
        selected_scalar=B.selectexecution(d,sc,sa,sb,71,67,35;β=.25f0,ranking=(scalar_choice,))
        @test selected_scalar==scalar_choice && selected_scalar.prepared isa B.PreparedPlan
        expected_scalar=B.launch(scalar,sc,sa,sb;β=.25f0)
        gemm!(sc,sa,sb;β=.25f0,ranking=(scalar_choice,))
        @test only(d.launches).args===expected_scalar.args
        @test typeof(only(d.launches).kern)===typeof(expected_scalar.kern)
    end
    @testset "installed plan proofs and capability signatures" begin
        clear_tuning!()
        B.installchoice!(d,c,a,b,choice)
        installed=B.measuredchoice(d,c,a,b)
        @test installed==choice && installed.prepared isa B.PreparedPlan
        d.size_reads=0
        @test B.selectexecution(d,c,a,b,128,128,64)==choice
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(fallback,))==fallback
        # The same operation on an operand of another alignment: proved for it.
        unaligned=B.measuredchoice(d,c,probe(Float16,(128,64),d;alignment=4),b)
        @test unaligned==choice && typeof(unaligned.prepared)!==typeof(installed.prepared)
        # An output with edge stores is another operation.
        @test B.measuredchoice(d,probe(Float32,(128,128),d;offset=2),a,b)===nothing
        # Every fact keys the installed choice.
        for changed in (facts(address=Int32),facts(barrier=false),facts(mapped=false),Mantle.DeviceCaps(facts();buffer_loads=true))
            d.limits=changed
            @test B.measuredchoice(d,c,a,b)===nothing
        end
        d.limits=facts(mapped=false)
        @test_throws ArgumentError B.installchoice!(d,c,a,b,choice)
        d.limits=facts()
        @test B.measuredchoice(d,c,a,b)==choice
        clear_tuning!(d)
        @test B.measuredchoice(d,c,a,b)===nothing
        clear_tuning!()
    end
    # The default is the first derived plan that runs the operation: Tensile's K32 plan
    # where the facts know the register layout and the operation is Tensile's NN problem,
    # the opaque derivation elsewhere.
    @testset "the derived default" begin
        clear_tuning!()
        A=probe(Float16,(256,256),d);Bm=probe(Float16,(256,256),d);C=probe(Float32,(256,256),d)
        selected=B.selectexecution(d,C,A,Bm,256,256,256)
        @test B.mapped_matrix(selected.config) && selected.prepared isa B.PreparedPlan
        gemm!(C,A,Bm;α=.5f0,β=.25f0,epi=abs)
        # 256^3 is 4 tiles for 20 cores: the default splits K, a product and a reduction.
        @test typeof(first(d.launches).kern)<:B.GemmKernel && length(d.launches)==(selected.splits==1 ? 1 : 2)
        rowmajor=probe(Float16,(256,256),d;steps=(256,1))
        @test !B.mapped_matrix(B.selectexecution(d,C,rowmajor,Bm,256,256,256).config)
        sa=probe(Float32,(256,256),d)
        @test B.atomof(B.plan_tile(B.selectexecution(d,C,sa,sa,256,256,256).config))<:B.OuterProduct
        d.limits=facts(mapped=false)
        @test !B.mapped_matrix(B.selectexecution(d,C,A,Bm,256,256,256).config)
        d.limits=facts()
        clear_tuning!()
    end
    # The layout algebra derives a plan once per specification, at generation time. At
    # 54bfcf93 every default selection rebuilt the reference plan, 1.5 MB and 1.2 ms per
    # call on gfx1151, and the untuned gemm! fell from 26.6 to 1.5 TFLOPS at 1024^3.
    @testset "default selection builds no plan per call" begin
        clear_tuning!()
        op=B.GemmOperation(c,a,b)
        spec=first(B.plan_specs(op,facts()))
        B.build(spec,op)
        @test @allocated(B.build(spec,op))<=64
        selection()=B.selectexecution(d,c,a,b,128,128,64)
        selection()
        @test @allocated(selection())<=16384
        clear_tuning!()
    end
end

function gpu(d)
    caps=Mantle.caps(d)
    @testset "public explicit plan GEMM and tuning $(typeof(d))" begin
        scalar=testplan(testtile(B.register_atom(B.register_lanes(caps)),2,2,2,2,16;exact=false,facts=caps),caps;layouts=(:k,:k))
        if fits(scalar,caps)
            ah=rand(Float32,71,35).-0.5f0;bh=rand(Float32,35,67).-0.5f0
            a=KI.allocate(d,Float32,size(ah));copyto!(a,ah)
            b=KI.allocate(d,Float32,size(bh));copyto!(b,bh)
            c=KI.allocate(d,Float32,(71,67));fill!(c,7f0)
            gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(ExecutionChoice(scalar,1),));KI.synchronize(d)
            @test Array(c)≈abs.(.75f0.*(ah*bh).+1.75f0) rtol=3e-5
            @test Array(a)==ah && Array(b)==bh
        else
            @test_skip fits(scalar,caps)
        end
        mapped=caps.mapped_matrix && Mantle.supports(caps,Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
        if !mapped
            @test_skip mapped
            return nothing
        end
        ah=rand(Float16,128,64).-Float16(.5);bh=rand(Float16,64,128).-Float16(.5)
        a=KI.allocate(d,Float16,size(ah));copyto!(a,ah)
        b=KI.allocate(d,Float16,size(bh));copyto!(b,bh)
        c=KI.allocate(d,Float32,(128,128));fill!(c,7f0)
        p=knownplan(depth=16,stagger=0)
        choice=ExecutionChoice(p,1)
        split=ExecutionChoice(p,2)
        expected=Float32.(ah)*Float32.(bh)
        for entry in (choice,split)
            fill!(c,7f0)
            gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(entry,));KI.synchronize(d)
            @test Array(c)≈abs.(.75f0.*expected.+1.75f0) rtol=3e-5
            @test Array(a)==ah && Array(b)==bh
        end
        fill!(c,7f0);clear_tuning!(d)
        result=tune(c,a,b;configs=(choice,split),rounds=1,target_seconds=.001,cache=true,verbose=false)
        @test Set(result.ranking)==Set((choice,split))
        @test all(x->x.config===p,result.ranking)
        @test all(==(7f0),Array(c)) && Array(a)==ah && Array(b)==bh
        @test B.selectexecution(d,c,a,b,128,128,64)==first(result.ranking)
        gemm!(c,a,b);KI.synchronize(d)
        @test Array(c)≈expected rtol=3e-5
        @test Array(a)==ah && Array(b)==bh
        clear_tuning!(d)
        # Without tuning, half-precision products take the derived default, exact or ragged.
        for (m,n,k) in ((256,384,512),(255,384,512))
            ah=rand(Float16,m,k).-Float16(.5);bh=rand(Float16,k,n).-Float16(.5)
            ch=rand(Float16,m,n).-Float16(.5);biash=rand(Float32,m).-.5f0
            a=KI.allocate(d,Float16,(m,k));copyto!(a,ah)
            b=KI.allocate(d,Float16,(k,n));copyto!(b,bh)
            c=KI.allocate(d,Float16,(m,n));copyto!(c,ch)
            bias=KI.allocate(d,Float32,(m,));copyto!(bias,biash)
            @test B.selectexecution(d,c,a,b,m,n,k).config isa B.GemmPlan
            gemm!(c,a,b;α=.75f0,β=-.25f0,bias,epi=abs);KI.synchronize(d)
            ref=abs.(.75 .* (Float64.(ah)*Float64.(bh)) .- .25 .* Float64.(ch) .+ Float64.(biash))
            @test maximum(abs.(Float64.(Array(c)).-ref))/maximum(ref)<2e-3
            @test Array(a)==ah && Array(b)==bh
        end
        clear_tuning!(d)
    end
end
end
