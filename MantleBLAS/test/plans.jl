module PlanTests
using Test, LinearAlgebra, Random
import Shaders
import KernelInterface as KI
import MantleBLAS as B
import MantleBLAS as MB
using Mantle
struct PlanSmokeDevice <: Mantle.Device end
struct PlanSmokeAllocation <: Exception end
Mantle.caps(::PlanSmokeDevice)=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
KI.allocate(::PlanSmokeDevice,::Type{T},dims::Tuple) where T = throw(PlanSmokeAllocation())
struct PlanHostDevice <: Mantle.Device
    limits::Mantle.DeviceCaps
    mapped::Bool
    phase_boundary::Bool
end
PlanHostDevice(limits,mapped)=PlanHostDevice(limits,mapped,false)
Mantle.caps(d::PlanHostDevice)=d.limits
B.address_index_type(::Type{PlanHostDevice})=Int64
Shaders.supports_coopmat_mapped(d::PlanHostDevice,::Shaders.MatrixShape)=d.mapped
Shaders.supports_compiler_phase_boundary(d::PlanHostDevice)=d.phase_boundary
struct PlanHostArray{T} <: AbstractMatrix{T}
    dims::Tuple{Int,Int}
    steps::Tuple{Int,Int}
    offset::Int
    alignment::Int
    device::PlanHostDevice
end
PlanHostArray(::Type{T},dims,d;steps=(1,dims[1]),offset=1,alignment=16) where T =
    PlanHostArray{T}(dims,steps,offset,alignment,d)
Base.size(a::PlanHostArray)=a.dims
Base.getindex(::PlanHostArray,args...)=error("host launch tests must not access array data")
Mantle.gemmstrides(a::PlanHostArray)=(a,a.offset,a.steps...)
Mantle.basealignment(a::PlanHostArray)=a.alignment
Mantle.KernelAbstractions.get_backend(a::PlanHostArray)=a.device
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
        # Tensile's UseSgprForGRO rule: uniform repetition offsets only with buffer loads,
        # and then up to 35 loads per thread over both copies (4 + 4 wide ones here, 32 + 32
        # element loads). These copies issue global loads, so every count takes lane
        # offsets; 10c4000d gave them uniform ones, on Vulkan too, where loads never are
        # buffer loads.
        @test B.copy_repetitions(p.copy_a)===B.copy_repetitions(p.copy_b)===B.LaneRepetitions()
        plain=B.Config{B.Coop,4,4,2,2,2,(2,2),true,8,Int32,1}
        copies=(B.operand_copy_plan(plain,:A,Float16),B.operand_copy_plan(plain,:B,Float16))
        @test map(B.copy_loads,copies,(true,true))==(4,4) && map(B.copy_loads,copies,(false,false))==(32,32)
        @test !any(B.buffer_loads,copies)
        @test all(c->B.copy_repetitions(c)===B.LaneRepetitions(),B.global_read_offsets(copies,4))
        @test B.uniform_read_offsets(true,8) && B.uniform_read_offsets(true,35)
        # 4 + 32 = 36 loads: one past the rule's bound.
        @test !B.uniform_read_offsets(true,36) && !B.uniform_read_offsets(false,8)
        # A swizzled B moves rows' units differently per repetition: no uniform delta.
        swizzled=B.reference_plan(depth=32,swizzled_b=true)
        @test B.uniform_repetitions(swizzled.copy_a,8) && !B.uniform_repetitions(swizzled.copy_b,8)
        # A lowered copy evaluates its partitions (CuTe's partition_S/D, composed at generation
        # time): the same rows, K and destinations as its copy map. A 192-row tile's passes do
        # not cover whole rows of blocks; its A partition composes at run time.
        tall=B.config_launch_plan(B.Config{B.Coop,3,4,4,2,4,(0,1),true,8,Int32,B.Pipeline{1,true,true}},
            Val(:r),Val(:k),Val(true),Val(true),Float16,Float16)
        guarded=B.config_launch_plan(B.Config{B.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1},
            Val(:k),Val(:r),Val(false),Val(false),Float32,Float32)
        for plan in (B.reference_plan(depth=16),B.reference_plan(depth=32),B.reference_plan(depth=32,buffers=2),
                     B.reference_plan(depth=32,swizzled_b=true),p,q,tall,guarded),copy in (plan.copy_a,plan.copy_b)
            part=B.copy_partition_layouts(copy)
            threads,values,reps=map(B.shape_size,B.layout_shape(copy.map.layout))
            @test all(part.rows((t,v,r))==copy.map(t,v,r)[1] && part.ks((t,v,r))==copy.map(t,v,r)[2] &&
                      part.destination((t,v,r))==B.destination_offset(copy,t,v,r)
                      for t in 0:threads-1,v in 0:values-1,r in 0:reps-1)
        end
        @test B.copy_partition_layouts(tall.copy_a).rows isa B.ComposedLayout
        @test B.copy_partition_layouts(p.copy_a).rows isa B.Layout
        @test B.plan_copy_access_static(Val(p.copy_a),(1,128),16,1,(128,64),Float16)==(true,true)
        # A uniform base needs 16-byte copies and 32-bit offsets over the whole K extent.
        @test B.plan_copy_access_static(Val(p.copy_a),(1,128),16,2,(128,64),Float16)==(false,false)
        @test !first(B.plan_copy_access_static(Val(p.copy_a),(128,1),16,1,(128,64),Float16))
        @test !last(B.plan_copy_access_static(Val(p.copy_a),(1,1<<30),16,1,(128,64),Float16))
        # A wide access lies wholly inside or past the extent along it (rows of A here).
        @test B.copy_access_metadata(p.copy_a).direction===:r
        @test !first(B.plan_copy_access_static(Val(p.copy_a),(1,128),16,1,(124,64),Float16))
        @test first(B.plan_copy_access_static(Val(p.copy_a),(1,128),16,1,(120,63),Float16))
        @test B.plan_address_legal(Int64,(65536,65536),1,(1,65536),2)
        @test !B.plan_address_legal(Int32,(65536,65536),1,(1,65536),2)
        # Narrow A/B alone does not establish legality of a large output plane.
        @test B.plan_address_legal(Int32,(65536,16),1,(1,65536),2)
        @test B.plan_address_legal(Int32,(16,65536),1,(1,16),2)
        @test !B.plan_address_legal(Int32,(65536,65536),1,(1,65536),1)
        @test B.plan_address_legal(Int32,(128,128),1,(1,128),2)
        @test !B.plan_address_legal(Int64,(128,128),1,(1,-128),2)
        @test B.address_index_type(Mantle.Device)==Int32
        for depth in (16,32)
            ref=B.reference_plan(;depth,stagger=depth==32 ? 32 : 0)
            @test B.pipeline_params(ref.pipeline).phases==depth÷16
            @test B.pipeline_params(ref.pipeline).operand_slots==1
            # The tiled MMA computes C^T = B^T A^T with interleaved row and paired
            # column fragments: its output partition places every accumulator element.
            @test B.atom_transposed(B.mma_atom(ref.matrix)) && B.mapped(ref.matrix)
            m,n=B.partition_output(ref.matrix)
            place(w,r,c,i,j)=(m((w%2,r,c,i)),n((w÷2,r,c,j)))
            @test all(place(w,r,c,i,j)==(64*(w%2)+4c+i,32*(w÷2)+2r+(j%2)+64*(j÷2))
                for w in 0:3,r in 0:15,c in 0:15,i in 0:3,j in 0:3)
            @test length(Set(place(w,r,c,i,j) for w in 0:3,r in 0:15,c in 0:15,i in 0:3,j in 0:3))==128*128
            @test B.validate_copy(ref.copy_a;runtime_strides=(1,128))
            @test B.validate_copy(ref.copy_b;runtime_strides=(depth,1))
            @test B.validate_plan(ref)
            # Shared A keeps the two K values of a fragment register together; a lane's
            # registers of one fragment lie 64 apart, its fragments 32·depth apart.
            sa=ref.copy_a.destination
            row(w,c,f)=64w+4c+f
            @test all(sa((row(w,c,f),2p+1))==sa((row(w,c,f),2p))+1 for w in 0:1,c in 0:15,f in 0:3,p in 0:depth÷2-1)
            @test all(sa((row(w,c,f),2p+2))==sa((row(w,c,f),2p))+64 for w in 0:1,c in 0:15,f in 0:3,p in 0:depth÷2-2)
            @test all(sa((row(w,c,f+1),0))==sa((row(w,c,f),0))+32depth for w in 0:1,c in 0:15,f in 0:2)
            @test sort([sa((r,k)) for r in 0:127,k in 0:depth-1][:])==0:128depth-1
            # K32 stores whole registers: the K pair of one row from consecutive
            # repetitions, two rows (16 bytes) at a time. K16 stores each repetition's
            # values on their own, one element at a time: shared memory pairs them.
            stores,unit=B.shared_stores(ref.copy_a,B.sharedwidth(B.plan_config(ref)))
            @test B.copy_store_width(ref.copy_a)===(depth==16 ? 1 : nothing)
            @test B.copy_store_width(ref.copy_b)===nothing
            # Tensile's UseSgprForGRO rule: global loads, not buffer loads, so a lane offset
            # per repetition, for every recipe.
            @test B.copy_repetitions(ref.copy_a)===B.copy_repetitions(ref.copy_b)===B.LaneRepetitions()
            # The one-element store atom is narrower than the pairs its threads fill:
            # its stores are fenced apart; the widest stores need no fence.
            @test B.fenced_stores(ref.copy_a,8)==(depth==16) && !B.fenced_stores(ref.copy_b,8)
            @test all(!s.direct for s in stores)
            if depth==32
                @test unit==4
                @test all(stores) do s
                    (q,v),(q1,v1)=s.sources[1],s.sources[2]
                    q1==q+1 && v1==v && ref.copy_a.map(0,v1,q1)==ref.copy_a.map(0,v,q).+(0,1)
                end
            else
                @test unit==1 && length(stores)==16
                @test all(s->length(s.sources)==1 && s.ready==first(only(s.sources)),stores)
                @test sort([only(s.sources) for s in stores])==[(q,v) for q in 0:3 for v in 0:3]
            end
            @test all(s->s.direct,first(B.shared_stores(ref.copy_b,8)))
            load=B.GlobalLoad(B.copy_width(ref.copy_b);alignment_bytes=B.copy_alignment(ref.copy_b))
            # B's values are consecutive in shared memory: a store atom as wide as the load
            # stores its whole chunks, as the default does.
            vector=B.CopyPlan(ref.copy_b.map,ref.copy_b.source,ref.copy_b.destination,load,B.SharedStore(B.copy_width(ref.copy_b)))
            @test first(B.shared_stores(vector,8))==first(B.shared_stores(ref.copy_b,8))
            # A store atom wider than what a thread's values fill has no lowering.
            wide=B.CopyPlan(ref.copy_a.map,ref.copy_a.source,ref.copy_a.destination,load,B.SharedStore(8))
            @test_throws B.UnsupportedPlan B.shared_stores(wide,8)
            @test_throws ArgumentError B.SharedStore(3)
            @test_throws ArgumentError B.GlobalLoad(8;alignment_bytes=3)
        end
        # Shared double buffering is a K32 recipe only (solution 71), exact tiles only.
        @test_throws B.UnsupportedPlan B.reference_plan(depth=16,buffers=2)
        @test_throws B.UnsupportedPlan B.reference_plan(buffers=2,exact=false)
        @test_throws B.UnsupportedPlan B.reference_plan(buffers=3)
        badsource=B.compose_layout(B.BlockPad(128*16,8),p.copy_a.source)
        bad=B.CopyPlan(p.copy_a.map,badsource,p.copy_a.destination,B.GlobalLoad(8;alignment_bytes=16))
        @test_throws B.UnsupportedPlan B.validate_plan(B.GemmPlan(cfg,bad,p.copy_b))
        # Exercise the maintained GPU helper's host setup without allocating or
        # submitting GPU work. In particular, its local B operand must not shadow
        # the module namespace used by fitsdevice/plan construction.
        @test_throws PlanSmokeAllocation checkcase(PlanSmokeDevice(),cfg,(1,1,1))
    end
end

"Host descriptor construction only; fake arrays cannot allocate, read or submit GPU work."
function host_launch()
    caps=Mantle.DeviceCaps(true,16,32,32,65536,1024,20,32)
    d=PlanHostDevice(caps,true)
    cfg=B.Config{B.Coop,4,4,2,2,1,(0,1),true,2,Int32,B.Pipeline{1,true,true}}
    p=B.GemmPlan(cfg)
    a=PlanHostArray(Float16,(128,64),d)
    b=PlanHostArray(Float16,(64,128),d)
    c=PlanHostArray(Float16,(128,128),d)
    @testset "Plan host construction and validation" begin
        for na in (false,true),nb in (false,true),offset in (1,2)
            aa=PlanHostArray(Float16,(128,64),d;steps=(1,na ? 128 : 1<<30),offset)
            bb=PlanHostArray(Float16,(64,128),d;steps=(1,nb ? 64 : 1<<30),offset)
            old=B.launch(cfg,c,aa,bb;static=false)
            planned=B.launch(p,c,aa,bb;static=false)
            @test planned.args===old.args
            @test (planned.ndrange,planned.group)==(old.ndrange,old.group)
            @test typeof(planned.kern)===B.PlannedGemmKernel{p,na && offset==1,nb && offset==1,false,Int64,Tuple{UInt32,UInt32,UInt32}}
            @test typeof(old.kern)===B.GemmKernel{cfg,na && offset==1,nb && offset==1,Int64,Tuple{UInt32,UInt32,UInt32}}
        end
        # Fallback decided per launch: one K block's offsets fit 32 bits either way,
        # the uniform base needs the whole K extent to.
        for (k,uniform) in ((2048,true),(2064,false))
            aa=PlanHostArray(Float16,(128,k),d;steps=(1,1<<20))
            bb=PlanHostArray(Float16,(k,128),d;steps=(1,k+8))
            planned=B.launch(p,c,aa,bb;static=false)
            old=B.launch(cfg,c,aa,bb;static=false)
            @test typeof(planned.kern)===B.PlannedGemmKernel{p,uniform,true,false,Int64,Tuple{UInt32,UInt32,UInt32}}
            @test typeof(old.kern)===B.GemmKernel{cfg,uniform,true,Int64,Tuple{UInt32,UInt32,UInt32}}
            @test planned.args[8]===old.args[8]===Val(true)
        end
        @test_throws DimensionMismatch B.launch(p,c,a,PlanHostArray(Float16,(63,128),d))
        @test_throws ArgumentError B.launch(p,c,a,b;splits=0)
        @test_throws ArgumentError B.launch(cfg,c,a,b;β=.5f0)
        @test_throws ArgumentError B.launch(p,c,a,b;β=.5f0)
        misaligned=PlanHostArray(Float16,(128,128),d;offset=2)
        @test_throws ArgumentError B.launch(cfg,misaligned,a,b)
        @test_throws ArgumentError B.launch(p,misaligned,a,b)
        @test_throws B.UnsupportedPlan B.launch(p,c,PlanHostArray(Float16,(128,64),d;steps=(1,-128)),b)
        @test_throws B.UnsupportedPlan B.launch(p,c,PlanHostArray(Float16,(128,64),d;steps=(1,Int(typemax(Int32))+1)),b)
        small=PlanHostDevice(Mantle.DeviceCaps(caps;sharedbudget=1024),true)
        @test_throws ArgumentError B.launch(p,PlanHostArray(Float16,(128,128),small),
            PlanHostArray(Float16,(128,64),small),PlanHostArray(Float16,(64,128),small))
        # The one-phase K16 recipe lowers through the bounded reference schedule but has
        # no later phase to keep its operand loads from: its boundaries only pin the copy
        # cadence, which lowers to nothing where unsupported, as in the Config prefetch
        # loop. A device without the phase boundary accepts it.
        mapped=B.reference_plan(depth=16,stagger=0)
        @test B.bounded_reference_pipeline(mapped) && !B.reuses_operand_slot(mapped)
        @test B.launch(mapped,misaligned,a,b;β=.5f0,static=false).args[end]==.5f0
        qualified=PlanHostDevice(caps,true,true)
        qa=PlanHostArray(Float16,(128,64),qualified); qb=PlanHostArray(Float16,(64,128),qualified)
        accepted=B.launch(mapped,PlanHostArray(Float16,(128,128),qualified;offset=2),qa,qb;β=.5f0,static=false)
        @test accepted.args[end]==.5f0
        @test accepted.args[10]===Val(false)
        @test_throws ArgumentError B.launch(mapped,PlanHostArray(Float64,(128,128),qualified),qa,qb)
        unavailable=PlanHostDevice(caps,false)
        @test_throws B.UnsupportedPlan B.launch(mapped,PlanHostArray(Float16,(128,128),unavailable),
            PlanHostArray(Float16,(128,64),unavailable),PlanHostArray(Float16,(64,128),unavailable))
        # The one-slot K32 recipe loads its second phase's operands into the slot of the
        # first: only the boundary keeps them behind the first phase's updates.
        bounded=B.reference_plan(depth=32,stagger=0)
        @test B.validate_plan(bounded) && B.reuses_operand_slot(bounded)
        @test_throws B.UnsupportedPlan B.launch(bounded,c,a,b;static=false)
        boundedlaunch=B.launch(bounded,PlanHostArray(Float16,(128,128),qualified),
            PlanHostArray(Float16,(128,64),qualified),PlanHostArray(Float16,(64,128),qualified);static=false)
        @test typeof(boundedlaunch.kern).parameters[1]===bounded
        staggered=B.reference_plan(depth=32)
        @test_throws B.UnsupportedPlan B.launch(staggered,PlanHostArray(Float16,(128,128),qualified),
            PlanHostArray(Float16,(128,256),qualified),PlanHostArray(Float16,(256,128),qualified);splits=2)
        # A mapped exact plan's epilogue stores whole fragment bundles (four consecutive
        # rows) as vectors only where the host proves a unit row stride and a four-element
        # aligned start for every bundle of the output: zero-based offset, column stride and
        # base alignment. Run-time checked stores everywhere else.
        vector(T,plan=mapped;kw...)=typeof(B.launch(plan,PlanHostArray(T,(128,128),qualified;kw...),qa,qb;static=false).kern).parameters[4]
        @test vector(Float16)
        @test vector(Float16;offset=5)
        @test !vector(Float16;offset=2)
        @test !vector(Float16;alignment=4)
        @test vector(Float16;alignment=8)
        @test vector(Float32)
        @test !vector(Float32;alignment=8)
        @test vector(Float16;steps=(1,132))
        @test !vector(Float16;steps=(1,130))
        @test !vector(Float16;steps=(128,1))
        @test !vector(Float16,B.reference_plan(depth=16,stagger=0,exact=false))
        @test B.vector_output(mapped,PlanHostArray(Float32,(128,128),qualified),1,1,128,128*128)
        @test !B.vector_output(mapped,PlanHostArray(Float32,(128,128),qualified),1,1,128,128*128+2)
        # Proven stores address the output with 32-bit byte offsets: at most 2^32 bytes.
        @test B.vector_output(mapped,PlanHostArray(Float16,(65536,32768),qualified),1,1,65536,0)
        @test !B.vector_output(mapped,PlanHostArray(Float16,(65536,32772),qualified),1,1,65536,0)
        # α = 1 reaches the epilogue as UnitScale, which scales by nothing.
        @test B.launch(mapped,PlanHostArray(Float16,(128,128),qualified),qa,qb;static=false).args[end-1]===B.UnitScale()
        @test B.launch(mapped,PlanHostArray(Float16,(128,128),qualified),qa,qb;α=.5f0,static=false).args[end-1]===.5f0
        @test B.launch(cfg,c,a,b;static=false).args[end-1]===B.UnitScale()
        @test 3f0*B.UnitScale()===3f0
        # 8-byte copy eligibility uses actual declared alignment and tile origins.
        copy=mapped.copy_a
        @test first(B.plan_copy_access_static(Val(copy),(1,128),8,1,(128,64),Float16))
        @test !first(B.plan_copy_access_static(Val(copy),(1,128),8,2,(128,64),Float16))
    end
    # Guarded tiles whose blocks of A or B or whose output tile span more than 4 GiB take
    # 64-bit bounded offsets, decided per launch from shape and strides; the host refused
    # them before (an ArgumentError). Spans that fit keep the 32-bit kernel.
    @testset "guarded tiles past 4 GiB take 64-bit bounded offsets" begin
        g=B.guardedconfig(cfg)
        offsets(l)=typeof(l.kern).parameters[end]
        bb=PlanHostArray(Float16,(64,129),d); cc=PlanHostArray(Float32,(129,129),d)
        # A's 128 x 16 block with its columns 2^28 elements apart: 7.5 GiB.
        far=PlanHostArray(Float16,(129,64),d;steps=(1,1<<28))
        near=PlanHostArray(Float16,(129,64),d;steps=(1,1<<20))
        for r in (g,B.GemmPlan(g))
            @test offsets(B.launch(r,cc,far,bb;static=false))===Tuple{UInt64,UInt32,UInt32}
            @test offsets(B.launch(r,cc,near,bb;static=false))===Tuple{UInt32,UInt32,UInt32}
            @test offsets(B.launch(r,cc,PlanHostArray(Float16,(129,64),d),PlanHostArray(Float16,(64,129),d;steps=(1,1<<28));
                static=false))===Tuple{UInt32,UInt64,UInt32}
            # An output tile of 128 columns of 9e6 rows: 4.3 GiB, and 1.2e9 elements of C.
            tall=PlanHostArray(Float32,(9_000_000,129),d)
            @test offsets(B.launch(r,tall,PlanHostArray(Float16,(9_000_000,64),d),bb;static=false))===Tuple{UInt32,UInt32,UInt64}
        end
        # Exact tiles have no bounded accesses.
        @test offsets(B.launch(cfg,c,PlanHostArray(Float16,(128,64),d;steps=(1,1<<28)),b;static=false))===Tuple{UInt32,UInt32,UInt32}
    end
    # Stores inside C index it with the kernel's index type (Int32): a Config launch whose
    # output has more elements than that refuses, as a plan launch does. It used to launch,
    # and the stores past 2^31 elements wrapped around.
    @testset "outputs past the index type are refused" begin
        wide=PlanHostArray(Float16,(1<<16,(1<<15)+128),d)
        a2=PlanHostArray(Float16,(1<<16,64),d); b2=PlanHostArray(Float16,(64,(1<<15)+128),d)
        @test_throws ArgumentError B.launch(cfg,wide,a2,b2;static=false)
        @test_throws B.UnsupportedPlan B.launch(p,wide,a2,b2;static=false)
        @test_throws ArgumentError B.launch(B.guardedconfig(cfg),PlanHostArray(Float32,(17_000_000,129),d),
            PlanHostArray(Float16,(17_000_000,64),d),PlanHostArray(Float16,(64,129),d);static=false)
        # An output just below the index type launches.
        fits=PlanHostArray(Float16,(1<<16,(1<<15)-128),d)
        @test B.launch(cfg,fits,a2,PlanHostArray(Float16,(64,(1<<15)-128),d);static=false) isa B.KernelLaunch
    end
end

# Maintained per-device checks, migrated from the validated compiler-plan experiment.
function devicecopy(d,x)
    a=KI.allocate(d,eltype(x),size(x)); copyto!(a,x); a
end

# `plans`: also the Config's two GemmPlans (copy orders), which must agree bit for bit.
function checkcase(d,cfg,shape; input=Float16,output=Float32,ta=false,tb=false,
                   α=1f0,β=0f0,bias=false,epi=identity,offset=false,splits=1,plans=true)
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
    candidates=plans ? (cfg,MB.GemmPlan(cfg;input_types=(input,input)),
                        MB.GemmPlan(cfg;input_types=(input,input),copy_order=(:k,:r))) : (cfg,)
    results=Matrix{output}[]
    for candidate in candidates
        copyto!(C,ch)
        launch=if splits==1
            MB.launch(candidate,C,A,B;α,β,bias=bias_d,epi,static=false)
        else
            P=Mantle.splitscratch(C,M,N,splits)
            main=MB.launch(candidate,C,A,B;splits,partials=P,static=false)
            reduction=MB.reduce_launch(C,P;α,β,bias=bias_d,epi)
            MB.launch!(d,(main,reduction))
            nothing
        end
        launch===nothing || MB.launch!(d,(launch,))
        KI.synchronize(d)
        got=Array(C)
        tolerance=output===Float16 ? 0.0015 : 3e-5
        @test isapprox(Float32.(got),reference;rtol=tolerance,atol=2e-5)
        offset && (@test Array(storage)[[1,end]]==[output(-7),output(-7)])
        push!(results,got)
    end
    # Identical math/fragment order should preserve bits when only copy ownership changes.
    @test allequal(results)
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
