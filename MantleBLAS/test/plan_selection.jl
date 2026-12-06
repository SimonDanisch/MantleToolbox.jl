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
        @test B.selectexecution(d,c,a,b,128,128,64;β=.5f0).config isa Type
        clear_tuning!()
    end
end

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
        mixed=tune(c,a,b;configs=(legacy,choice),rounds=1,target_seconds=.001)
        @test Set(mixed.ranking)==Set((legacy,choice))
        @test all(==(7f0),Array(c)) && Array(a)==ah && Array(b)==bh
        result=tune(c,a,b;configs=(choice,split),rounds=1,target_seconds=.001,cache=true)
        @test Set(result.ranking)==Set((choice,split))
        @test all(x->x.config===p,result.ranking)
        @test all(==(7f0),Array(c)) && Array(a)==ah && Array(b)==bh
        @test B.selectexecution(d,c,a,b,128,128,64)==first(result.ranking)
        gemm!(c,a,b);KI.synchronize(d)
        @test Array(c)≈expected rtol=3e-5
        @test Array(a)==ah && Array(b)==bh
        clear_tuning!(d)
    end
end
end
