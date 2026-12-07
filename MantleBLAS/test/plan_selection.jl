module PlanSelectionTests
using Test, Mantle, MantleBLAS
import Shaders
import KernelInterface as KI
import MantleBLAS as B

mutable struct ProbeDevice <: Mantle.Device
    limits::Mantle.DeviceCaps
    mapped::Bool
    phase::Bool
    address::DataType
    size_reads::Int
    launches::Any
end
Mantle.caps(d::ProbeDevice)=d.limits
B.address_index_type(d::ProbeDevice)=d.address
B.supports_workgroup_bound(::Type{ProbeDevice})=true
Shaders.supports_coopmat_mapped(d::ProbeDevice,::Shaders.MatrixShape)=d.mapped
Shaders.supports_compiler_phase_boundary(d::ProbeDevice)=d.phase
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

function cpu()
    caps=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
    d=ProbeDevice(caps,true,true,Int64,0,nothing)
    a=probe(Float16,(128,64),d);b=probe(Float16,(64,128),d);c=probe(Float32,(128,128),d)
    p=B.reference_plan(depth=16,stagger=0)
    choice=ExecutionChoice(p,1;workgroup_bound=128)
    cfg=B.plan_config(p);fallback=ExecutionChoice(cfg,1)
    @testset "explicit compiler plans in public selection" begin
        clear_tuning!()
        selected=B.selectexecution(d,c,a,b,128,128,64;ranking=(choice,))
        @test selected.config===p
        @test selected==choice && isequal(selected,choice) && hash(selected)==hash(choice)
        @test selected.splits==1 && selected.workgroup_bound==128
        @test selected.prepared isa B.PreparedPlan
        @test isbitstype(typeof(selected.prepared))
        d.size_reads=0
        again=B.selectexecution(d,c,a,b,128,128,64;ranking=(choice,))
        @test again==selected && typeof(again.prepared)===typeof(selected.prepared)
        @test d.size_reads==0 # Exact hits do not reconstruct address/span proofs.
        expected=B.launch(p,c,a,b;α=.75f0,β=.25f0,epi=abs,workgroup_bound=128)
        gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(choice,))
        actual=only(d.launches)
        @test typeof(actual.kern)===typeof(expected.kern)
        @test actual.args===expected.args
        @test (actual.ndrange,actual.group,actual.workgroup_bound)==(expected.ndrange,expected.group,expected.workgroup_bound)
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(fallback,choice))===fallback
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(p,)).config===p
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=Iterators.Stateful((choice,)))==choice
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=Iterators.Stateful((fallback,)))===fallback
        changed=probe(Float16,(128,64),d;offset=2)
        shifted=B.selectexecution(d,c,changed,b,128,128,64;ranking=(choice,))
        @test shifted.config===p && typeof(shifted.prepared)!==typeof(selected.prepared)
        bad=probe(Float16,(128,64),d;steps=(1,-128))
        @test B.prepare_execution(choice,d,c,bad,b,128,128,64)===nothing
        @test B.prepare_execution(choice,d,probe(Float64,(128,128),d),a,b,128,128,64)===nothing
        d.mapped=false
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(choice,fallback))===fallback
        d.mapped=true;d.phase=false
        # The one-phase K16 recipe reuses no operand slot, so a mapped device without
        # the phase boundary (CUDA) selects and tunes it; the one-slot K32 recipe not.
        @test B.prepare_execution(choice,d,c,a,b,128,128,64)==choice
        @test Set(B.operation_tuningchoices((fallback,choice),d,c,a,b,128,128,64))==Set((fallback,choice))
        bounded=ExecutionChoice(B.reference_plan(depth=32,stagger=0),1)
        @test B.prepare_execution(bounded,d,c,a,b,128,128,64)===nothing
        d.phase=true
        @test B.prepare_execution(bounded,d,c,a,b,128,128,64)!==nothing
        staggered=ExecutionChoice(B.reference_plan(depth=32),2)
        @test B.prepare_execution(staggered,d,c,a,b,128,128,64)===nothing
        split=ExecutionChoice(p,2;workgroup_bound=128)
        gemm!(c,a,b;ranking=(split,))
        @test length(d.launches)==2
        @test first(d.launches).workgroup_bound==128
        @test last(d.launches).workgroup_bound===nothing && last(d.launches).group==256
        @test first(d.launches).args[11]===Val(true)
        @test Set(B.operation_tuningchoices((fallback,choice),d,c,a,b,128,128,64))==Set((fallback,choice))
        d.mapped=false
        @test B.operation_tuningchoices((choice,fallback),d,c,a,b,128,128,64)==[fallback]
        scalar=B.Config{B.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1}
        opaque=B.GemmPlan(scalar;input_types=(Float32,Float32),copy_order=(:k,:k))
        sa=probe(Float32,(71,35),d);sb=probe(Float32,(35,67),d);sc=probe(Float32,(71,67),d)
        opaque_choice=ExecutionChoice(opaque,1)
        selected_opaque=B.selectexecution(d,sc,sa,sb,71,67,35;β=.25f0,ranking=(opaque_choice,))
        @test selected_opaque==opaque_choice && selected_opaque.prepared isa B.PreparedPlan
        expected_opaque=B.launch(opaque,sc,sa,sb;β=.25f0)
        gemm!(sc,sa,sb;β=.25f0,ranking=(opaque_choice,))
        @test only(d.launches).args===expected_opaque.args
        @test typeof(only(d.launches).kern)===typeof(expected_opaque.kern)
        d.mapped=true
    end
    @testset "installed plan proofs and capability signatures" begin
        clear_tuning!()
        B.installchoice!(d,c,a,b,128,128,64,choice)
        installed=B.measuredchoice(d,c,a,b,128,128,64)
        @test installed==choice && installed.prepared isa B.PreparedPlan
        d.size_reads=0
        @test B.selectexecution(d,c,a,b,128,128,64)==choice
        @test d.size_reads==0
        @test B.selectexecution(d,c,a,b,128,128,64;ranking=(fallback,))===fallback
        @test B.measuredchoice(d,c,probe(Float16,(128,64),d;alignment=4),b,128,128,64)===nothing
        @test B.measuredchoice(d,probe(Float32,(128,128),d;offset=2),a,b,128,128,64)===nothing
        d.address=Int32
        @test B.measuredchoice(d,c,a,b,128,128,64)===nothing
        d.address=Int64;d.phase=false
        @test B.measuredchoice(d,c,a,b,128,128,64)===nothing
        d.phase=true;d.mapped=false
        @test B.measuredchoice(d,c,a,b,128,128,64)===nothing
        @test_throws ArgumentError B.installchoice!(d,c,a,b,128,128,64,choice)
        d.mapped=true
        @test B.measuredchoice(d,c,a,b,128,128,64)==choice
        clear_tuning!(d)
        @test B.measuredchoice(d,c,a,b,128,128,64)===nothing
        @test !haskey(B.PLAN_RANKED.devices,d)
        @test B.selectexecution(d,c,a,b,128,128,64;β=.5f0)==default_choice()
        clear_tuning!()
    end
    # On gfx1151 the Config policy ran at 58-87% of the fastest measured kernel at all
    # 13 fp16 shapes from 512^3 to 4096^3; the bounded K32 reference plan at 85-100%.
    @testset "default plan where the device proves it" begin
        clear_tuning!()
        selected=B.selectexecution(d,c,a,b,128,128,64)
        @test selected==default_choice() && selected.prepared isa B.PreparedPlan
        gemm!(c,a,b;α=.5f0,β=.25f0,epi=abs)
        @test typeof(only(d.launches).kern)<:B.PlannedGemmKernel
        @test only(d.launches).workgroup_bound==128
        # Ragged shapes, transposed or single-precision inputs and devices without
        # mapped matrices or phase boundaries keep the Config policy.
        ra=probe(Float16,(127,64),d);rc=probe(Float32,(127,128),d)
        @test B.selectexecution(d,rc,ra,b,127,128,64).config isa Type
        rowmajor=probe(Float16,(128,64),d;steps=(64,1))
        @test B.selectexecution(d,c,rowmajor,b,128,128,64).config isa Type
        sa=probe(Float32,(128,64),d);sb=probe(Float32,(64,128),d)
        @test B.selectexecution(d,c,sa,sb,128,128,64).config isa Type
        d.phase=false
        @test B.selectexecution(d,c,a,b,128,128,64).config isa Type
        d.phase=true;d.mapped=false
        @test B.selectexecution(d,c,a,b,128,128,64).config isa Type
        d.mapped=true
        clear_tuning!()
    end
    # The layout algebra derives a plan once per signature, at generation time. At
    # 54bfcf93 every default selection rebuilt the reference plan, 1.5 MB and 1.2 ms per
    # call on gfx1151, and the untuned gemm! fell from 26.6 to 1.5 TFLOPS at 1024^3.
    @testset "default selection derives no plan per call" begin
        clear_tuning!()
        reference()=B.reference_plan(depth=32,group=2,stagger=0)
        canonical()=B.GemmPlan(cfg;input_types=(Float16,Float16))
        selection()=B.selectexecution(d,c,a,b,128,128,64)
        reference();canonical();selection()
        @test @allocated(reference())==0
        @test @allocated(canonical())==0
        # A cached lookup: 2352 bytes in 24 allocations on Julia 1.12.
        @test @allocated(selection())<=4096
        clear_tuning!()
    end
    @testset "tuning measures the reference plans" begin
        @test B.supported(B.Coop,caps,Float16,Float16)
        available=B.tuningcandidates(caps,128,128,64,Float16,Float16,Float32)
        @test Set(filter(x->x isa B.GemmPlan,available))==Set(B.reference_candidates())
        @test B.reference_plan(depth=32) in available && B.reference_plan(depth=32,buffers=2) in available
        @test B.reference_plan(depth=16) in available && default_choice().config in available
        @test !any(x->x isa B.GemmPlan,B.tuningcandidates(caps,128,128,64,Float32,Float32,Float32))
        # A bare plan is measured like a Config: with and without a matching bound.
        # Unbounded, the reference plans ran at 4 TFLOPS on gfx1151.
        k16=B.reference_plan(depth=16,stagger=0)
        @test Set(B.operation_tuningchoices((k16,),d,c,a,b,128,128,64))==
            Set((ExecutionChoice(k16,1),ExecutionChoice(k16,1;workgroup_bound=128)))
        @test B.operation_tuningchoices((choice,),d,c,a,b,128,128,64)==[choice]
        d.mapped=false
        @test isempty(B.operation_tuningchoices((k16,),d,c,a,b,128,128,64))
        d.mapped=true
    end
end
default_choice()=ExecutionChoice(B.reference_plan(depth=32,group=2,stagger=0),1;workgroup_bound=128)

function gpu(d)
    mapped=Shaders.supports_coopmat_mapped(d,Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
    @testset "public explicit plan GEMM and tuning $(typeof(d))" begin
        scalar=B.Config{B.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1}
        if B.fitsdevice(scalar,Mantle.caps(d),Float32)
            ah=rand(Float32,71,35).-0.5f0;bh=rand(Float32,35,67).-0.5f0
            a=KI.allocate(d,Float32,size(ah));copyto!(a,ah)
            b=KI.allocate(d,Float32,size(bh));copyto!(b,bh)
            c=KI.allocate(d,Float32,(71,67));fill!(c,7f0)
            opaque=B.GemmPlan(scalar;input_types=(Float32,Float32),copy_order=(:k,:k))
            gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(ExecutionChoice(opaque,1),));KI.synchronize(d)
            @test Array(c)≈abs.(.75f0.*(ah*bh).+1.75f0) rtol=3e-5
            @test Array(a)==ah && Array(b)==bh
        else
            @test_skip B.fitsdevice(scalar,Mantle.caps(d),Float32)
        end
        if !mapped
            @test_skip mapped
            return nothing
        end
        ah=rand(Float16,128,64).-Float16(.5);bh=rand(Float16,64,128).-Float16(.5)
        a=KI.allocate(d,Float16,size(ah));copyto!(a,ah)
        b=KI.allocate(d,Float16,size(bh));copyto!(b,bh)
        c=KI.allocate(d,Float32,(128,128));fill!(c,7f0)
        p=B.reference_plan(depth=16,stagger=0)
        bound=B.supports_workgroup_bound(d) ? 128 : nothing
        choice=ExecutionChoice(p,1;workgroup_bound=bound)
        split=ExecutionChoice(p,2;workgroup_bound=bound)
        expected=Float32.(ah)*Float32.(bh)
        for entry in (choice,split)
            fill!(c,7f0)
            gemm!(c,a,b;α=.75f0,β=.25f0,epi=abs,ranking=(entry,));KI.synchronize(d)
            @test Array(c)≈abs.(.75f0.*expected.+1.75f0) rtol=3e-5
            @test Array(a)==ah && Array(b)==bh
        end
        fill!(c,7f0);clear_tuning!(d)
        legacy=ExecutionChoice(B.plan_config(p),1;workgroup_bound=bound)
        mixed=tune(c,a,b;configs=(legacy,choice),rounds=1,target_seconds=.001,verbose=false)
        @test Set(mixed.ranking)==Set((legacy,choice))
        @test all(==(7f0),Array(c)) && Array(a)==ah && Array(b)==bh
        result=tune(c,a,b;configs=(choice,split),rounds=1,target_seconds=.001,cache=true,verbose=false)
        @test Set(result.ranking)==Set((choice,split))
        @test all(x->x.config===p,result.ranking)
        @test all(==(7f0),Array(c)) && Array(a)==ah && Array(b)==bh
        @test B.selectexecution(d,c,a,b,128,128,64)==first(result.ranking)
        gemm!(c,a,b);KI.synchronize(d)
        @test Array(c)≈expected rtol=3e-5
        @test Array(a)==ah && Array(b)==bh
        clear_tuning!(d)
        # Without tuning, exact half-precision products take the default plan where
        # the device proves it; the ragged one keeps the Config policy.
        planned=B.defaultplans(d,Float16,Float16,Float16,(:r,:k))!==nothing
        for (m,n,k) in ((256,384,512),(255,384,512))
            ah=rand(Float16,m,k).-Float16(.5);bh=rand(Float16,k,n).-Float16(.5)
            ch=rand(Float16,m,n).-Float16(.5);biash=rand(Float32,m).-.5f0
            a=KI.allocate(d,Float16,(m,k));copyto!(a,ah)
            b=KI.allocate(d,Float16,(k,n));copyto!(b,bh)
            c=KI.allocate(d,Float16,(m,n));copyto!(c,ch)
            bias=KI.allocate(d,Float32,(m,));copyto!(bias,biash)
            @test (B.selectexecution(d,c,a,b,m,n,k).config isa B.GemmPlan)==(planned && m%128==0)
            gemm!(c,a,b;α=.75f0,β=-.25f0,bias,epi=abs);KI.synchronize(d)
            ref=abs.(.75 .* (Float64.(ah)*Float64.(bh)) .- .25 .* Float64.(ch) .+ Float64.(biash))
            @test maximum(abs.(Float64.(Array(c)).-ref))/maximum(ref)<2e-3
            @test Array(a)==ah && Array(b)==bh
        end
        clear_tuning!(d)
    end
end
end
