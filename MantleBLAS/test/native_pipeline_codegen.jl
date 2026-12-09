module NativePipelineCodegenTests
using Test
import Shaders
using Mantle, MantleBLAS
import KernelInterface as KI
const MB=MantleBLAS

# Offline contract: a bounded two-phase recipe must retain its compiler boundary.
# This fixture uses only KI operations; the backend selects instruction lowering.
struct PhaseKernel{Hint} <: Function end
@generated function (::PhaseKernel{Hint})(C,A,B) where Hint
    plan=MB.reference_plan(depth=32)
    la=QuoteNode(MB.operand_memory_layout(plan,:A));lb=QuoteNode(MB.operand_memory_layout(plan,:B))
    output=MB.output_map_type(plan.matrix,Int32)
    phases=Expr(:block)
    for phase in 0:1
        for i in 0:3
            a=Symbol(:a_,i)
            push!(phases.args,quote
                map_a=MB.MatrixMemoryMap($la,(wave%Int32(2),Int32($i),Int32($phase)),Int32(0))
                $a=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixB},
                    pointer(sA),map_a)
            end)
        end
        for j in 0:3
            b=Symbol(:b_,j)
            push!(phases.args,quote
                map_b=MB.MatrixMemoryMap($lb,(wave÷Int32(2),Int32($j),Int32($phase)),Int32(0))
                $b=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixA},
                    pointer(sB),map_b)
            end)
        end
        for j in 0:3,i in 0:3
            c=Symbol(:c_,i,:_,j);a=Symbol(:a_,i);b=Symbol(:b_,j)
            push!(phases.args,:($c=muladd($b,$a,$c)))
        end
        Hint && phase==0 && push!(phases.args,:(Shaders.compiler_phase_boundary()))
    end
    init=Expr(:block);store=Expr(:block)
    for j in 0:3,i in 0:3
        c=Symbol(:c_,i,:_,j)
        push!(init.args,:($c=Shaders.coopmat_zero(Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator})))
        push!(store.args,quote
            map_c=$output(Int32(0),Int32(0),wave%Int32(2),wave÷Int32(2),
                Int32($i),Int32($j),Int32(0),Int32(1),Int32(128))
            Shaders.coopmat_store_mapped(pointer(C),$c,map_c)
        end)
    end
    quote
        sA=KI.localmemory(Float16,Val((4096,)))
        sB=KI.localmemory(Float16,Val((4608,)))
        tid=(KI.get_local_id().x-1)%Int32;wave=tid÷Int32(32)
        for q in Int32(0):Int32(31)
            idx=tid+Int32(128)*q+Int32(1)
            @inbounds sA[idx]=A[idx]
        end
        for q in Int32(0):Int32(35)
            idx=tid+Int32(128)*q+Int32(1)
            @inbounds sB[idx]=B[idx]
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
        $init
        $phases
        $store
        nothing
    end
end

function llvm_phase_loads(ir)
    definitions=Dict{String,Vector{String}}(); positions=Dict{String,Int}()
    loads=Set{String}(); products=Vector{Vector{String}}(); boundary=0
    for (line,text) in enumerate(split(ir,'\n'))
        assignment=match(r"^\s*(%[-\w.]+) = (.*)",text)
        if assignment!==nothing
            name,rhs=assignment.captures
            definitions[name]=[m.match for m in eachmatch(r"%[-\w.]+",rhs)]
            positions[name]=line
            occursin("load ",rhs) && occursin("addrspace(3)",rhs) && push!(loads,name)
        end
        occursin("call void @llvm.amdgcn.sched.barrier",text) && (boundary=line)
        if occursin(" = call <8 x float> @llvm.amdgcn.wmma",text)
            push!(products,[m.captures[1] for m in eachmatch(r"<16 x half> (%[-\w.]+)",text)])
        end
    end
    function roots(name,seen=Set{String}())
        name in seen && return Set{String}()
        push!(seen,name)
        name in loads && return Set((name,))
        result=Set{String}()
        for dependency in get(definitions,name,String[])
            union!(result,roots(dependency,seen))
        end
        result
    end
    phase_roots=[Set{String}() for _ in 1:2]
    length(products)==32 || error("expected32 representative matrix instructions")
    for (i,operands) in enumerate(products)
        length(operands)==2 || error("unexpected matrix intrinsic operand schema")
        for operand in operands
            union!(phase_roots[(i-1)÷16+1],roots(operand))
        end
    end
    (;boundary,positions,phase_roots)
end

"""The stripped lines, comments included, of the first loop with matrix instructions."""
function main_loop_lines(asm)
    lines=split(asm,'\n');labels=Dict{String,Int}()
    for (i,l) in enumerate(lines)
        m=match(r"^(\.LBB\d+_\d+):",l);m===nothing || (labels[m.captures[1]]=i)
    end
    for (i,l) in enumerate(lines)
        m=match(r"^\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)",l)
        (m===nothing || get(labels,m.captures[1],i)>=i) && continue
        body=strip.(lines[labels[m.captures[1]]:i])
        any(startswith("v_wmma"),body) && return body
    end
    error("no loop with matrix instructions")
end

"""The first loop with matrix instructions in `asm`: its WMMA count and, for every global
load, shared store and workgroup barrier in it, the WMMAs issued before it."""
function main_loop(asm)
    wmma=0;loads=Int[];stores=Int[];barriers=Int[]
    for b in main_loop_lines(asm)
        startswith(b,"v_wmma") && (wmma+=1)
        startswith(b,"global_load") && push!(loads,wmma)
        startswith(b,"ds_store") && push!(stores,wmma)
        startswith(b,"s_barrier") && push!(barriers,wmma)
    end
    (;wmma,loads,stores,barriers)
end

"Offline gfx1151 compilation needs Mantle's ROCm extension, loaded with AMDGPU."
supported()=Base.get_extension(Mantle,:MantleROCmExt)!==nothing

function cpu(;artifact_dir=nothing)
    gc=Mantle.GPUCompiler;amd=Base.get_extension(Mantle,:MantleROCmExt).AMDGPU
    target=gc.GCNCompilerTarget(;dev_isa="gfx1151",features="+wavefrontsize32,-wavefrontsize64",maxthreads=128)
    config=gc.CompilerConfig(target,amd.Compiler.HIPCompilerParams(false,true,true);kernel=true,always_inline=true)
    half=amd.ROCDeviceArray{Float16,1,amd.AS.Global}
    single=amd.ROCDeviceArray{Float32,1,amd.AS.Global}
    # The Config prefetch kernel's global copies keep the schedule's place among the
    # WMMAs whatever the copy addressing: 56362f22's 32-bit lane offsets moved all four
    # from after the eighth WMMA to before the first, and cost 4% at 1024^3.
    @testset "Native Config prefetch cadence" begin
        cfg=MB.Config{MB.Coop,4,4,2,2,1,(0,1),true,2,Int32,MB.Pipeline{1,true,true}}
        matrix=amd.ROCDeviceArray{Float16,2,amd.AS.Global}
        tt=Tuple{matrix,matrix,matrix,Nothing,typeof(identity),Val{:r},Val{:k},Val{true},Val{true},Val{false},Val{false},
                 Tuple{ntuple(Returns(Int32),14)...,ntuple(Returns(Mantle.FastDiv32),3)...},Float32,Float32}
        for uniform in (true,false)
            world=Base.get_world_counter()
            job=gc.CompilerJob(gc.methodinstance(MB.GemmKernel{cfg,uniform,uniform,Int64,Tuple{UInt32,UInt32,UInt32}},tt,world),config,world)
            asm=sprint(io->gc.code_native(io,job))
            artifact_dir===nothing || write(joinpath(mkpath(artifact_dir),"config-prefetch-$(uniform ? "uniform" : "blockbase").s"),asm)
            @test main_loop(asm)==(;wmma=16,loads=[0,1,2,3],stores=[15,15,15,15],barriers=[14,16])
            @test occursin(r"\.private_segment_fixed_size:\s*0",asm)
        end
    end
    matrix=amd.ROCDeviceArray{Float16,2,amd.AS.Global}
    gemm_tt=Tuple{matrix,matrix,matrix,Nothing,typeof(identity),Val{:r},Val{:k},Val{true},Val{true},Val{false},Val{false},
                  Tuple{ntuple(Returns(Int32),14)...,ntuple(Returns(Mantle.FastDiv32),3)...},Float32,Float32}
    function gemm_asm(kernel,name;tt=gemm_tt)
        world=Base.get_world_counter()
        job=gc.CompilerJob(gc.methodinstance(typeof(kernel),tt,world),config,world)
        asm=sprint(io->gc.code_native(io,job))
        artifact_dir===nothing || write(joinpath(mkpath(artifact_dir),name*".s"),asm)
        asm
    end
    # 1e47f87c fenced every copy of the 512^3 tuned pick on its own: the two copies before
    # each of phase 0's first six updates issued one by one, each behind its address
    # arithmetic, and the kernel lost 2.5%. A run of copies is one region and one clause.
    @testset "Native Config copy runs issue as clauses" begin
        cfg=MB.Config{MB.Coop,2,4,2,2,4,(1,3),true,8,Int32,MB.Pipeline{1,true,true}}
        asm=gemm_asm(MB.GemmKernel{cfg,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"config-tuned512-copies")
        @test main_loop(asm).loads==[0,0,1,1,2,2,3,3,4,4,5,5]
        loop=main_loop_lines(asm)
        loads=findall(startswith("global_load"),loop)
        @test length(loads)==12
        for (first,second) in Iterators.partition(loads,2)
            @test !any(startswith("; sched_barrier"),loop[first:second])
            @test any(startswith("s_clause 0x1"),loop[max(1,first-4):first])
        end
        @test occursin(r"\.private_segment_fixed_size:\s*0",asm)
    end
    # The reference recipes keep the two K values of every A fragment register next to each
    # other in shared memory, so one 32-bit read fills a register. 1e47f87c read A
    # row-contiguous: LLVM merged the halves of four fragments into 64-bit reads and
    # repacked them with 44 (K16) or 88 (K32) v_mov_b16 per tile, and waited between the
    # 16-bit reads that fill one register.
    @testset "Native reference A fragments read whole registers" begin
        for depth in (16,32)
            plan=MB.reference_plan(;depth)
            asm=gemm_asm(MB.PlannedGemmKernel{plan,true,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k$depth-paired")
            loop=main_loop_lines(asm)
            @test main_loop(asm).wmma==depth
            @test !any(l->startswith(l,"ds_load_u16") || startswith(l,"ds_load_b64") || startswith(l,"ds_load_2addr_b64"),loop)
            @test count(startswith("ds_load_2addr_b32"),loop)==depth
            @test count(startswith("ds_load_b128"),loop)==depth÷2
            @test occursin(r"\.private_segment_fixed_size:\s*0",asm)
        end
    end
    # The K16 recipe's A pairs are interleaved by single-element shared stores, one
    # compiler region per repetition: no register moves in the loop. Unfenced, LLVM merged
    # the element stores of neighbouring repetitions back into pairs (10 v_mov_b16). K32
    # keeps its register pairs (its store atom is the default, as wide as they fill).
    @testset "Native K16 reference interleaves A pairs in shared memory" begin
        for depth in (16,32)
            asm=gemm_asm(MB.PlannedGemmKernel{MB.reference_plan(;depth),true,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k$depth-stores")
            loop=main_loop_lines(asm)
            elements=count(l->startswith(l,"ds_store_b16 ") || startswith(l,"ds_store_b16_d16_hi "),loop)
            moves=count(startswith("v_mov_b16"),loop)
            @test depth==16 ? (elements,moves)==(16,0) : elements==0 && moves>0
        end
        # With uniform repetition offsets (`UniformRepetitions`, Tensile's SGPR offsets, which
        # it takes for buffer loads) the four copies of each operand share one lane offset and
        # the copies' deltas are uniform bases: one vector address operation per operand.
        k16=MB.reference_plan(depth=16)
        uniform=MB.GemmPlan(MB.plan_config(k16),MB.with_repetitions(k16.copy_a,MB.UniformRepetitions()),
            MB.with_repetitions(k16.copy_b,MB.UniformRepetitions());matrix=k16.matrix,pipeline=k16.pipeline,
            traversal=k16.traversal,storage_elements=MB.plan_storage(k16))
        loop=main_loop_lines(gemm_asm(MB.PlannedGemmKernel{uniform,true,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k16-uniform-offsets"))
        @test count(l->startswith(l,"v_") && !startswith(l,"v_wmma"),loop)==2
        @test count(startswith("global_load_b64 "),loop)==8
    end
    # A launch whose output the host proved (vector_output) stores every register of a
    # four-fragment bundle with one 64-bit store and no run-time contiguity or alignment
    # test. Those tests, their 64-bit address compares and the scalar fallback cost the
    # K32 plan 6% at 4096x4096x256 on gfx1151 (25.7 vs 27.2 TFLOPS).
    #
    # The 64-bit compares are counted with either predicate: which of `eq` and `ne` a test
    # ends up with is the canonical form Julia's LLVM picks, and that differs between
    # Julia 1.12 (LLVM 18: 38 ne + 69 eq in the checked epilogue) and Julia 1.13 (LLVM 20:
    # 64 ne + 43 eq) for the same gfx1151 code. Two of those, and the proven kernel's only
    # two, were the exception signal's 64-bit compare-and-swap while the tile mapping's
    # divisions could throw; with `griddivrem` nothing throws (grid_division.jl), and Julia
    # 1.13 leaves 64 ne + 41 eq.
    @testset "Native reference epilogue stores proven bundles as vectors" begin
        plan=MB.reference_plan(depth=32,stagger=0)
        for vector in (false,true)
            asm=gemm_asm(MB.PlannedGemmKernel{plan,true,true,vector,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k32-output-$(vector ? "proven" : "checked")")
            @test count(r"(?m)^\s*global_store_b64 ",asm)==32
            @test count(r"(?m)^\s*global_store_b16 ",asm)==(vector ? 0 : 64)
            @test count(r"(?m)^\s*v_cmp_(?:eq|ne)_u64",asm)==(vector ? 0 : 105)
        end
        # α = 1 launches pass UnitScale: the epilogue multiplies by nothing.
        unit=Tuple{gemm_tt.parameters[1:end-2]...,MB.UnitScale,Float32}
        asm=gemm_asm(MB.PlannedGemmKernel{plan,true,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k32-output-unit-alpha";tt=unit)
        vector_multiply=r"v_(?:dual_)?mul_f32"
        @test !occursin(vector_multiply,asm) && count(r"(?m)^\s*global_store_b64 ",asm)==32
        @test occursin(vector_multiply,gemm_asm(MB.PlannedGemmKernel{plan,true,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(),"reference-k32-output-proven"))
    end
    tt=Tuple{single,half,half}
    @testset "Native compiler operand phase boundary" begin
        for hint in (false,true)
            world=Base.get_world_counter()
            job=gc.CompilerJob(gc.methodinstance(PhaseKernel{hint},tt,world),config,world)
            asm=sprint(io->gc.code_native(io,job));ir=sprint(io->gc.code_llvm(io,job;dump_module=true,raw=true))
            if artifact_dir!==nothing
                mkpath(artifact_dir)
                name=joinpath(artifact_dir,hint ? "hint" : "plain")
                write(name*".s",asm);write(name*".ll",ir)
            end
            @test count("v_wmma",asm)==32
            @test count(r"(?m)^\s*s_barrier\s*$",asm)==1
            @test occursin(r"\.private_segment_fixed_size:\s*0",asm)
            proof=llvm_phase_loads(ir)
            @test isempty(intersect(proof.phase_roots...))
            if hint
                @test proof.boundary>0
                @test !isempty(proof.phase_roots[2])
                @test all(proof.positions[x]>proof.boundary for x in proof.phase_roots[2])
                sections=split(asm,"; sched_barrier")
                @test length(sections)==2
                @test count("v_wmma",sections[1])==16
                @test count("v_wmma",sections[2])==16
            else
                @test proof.boundary==0
            end
        end
    end
    nothing
end
end
