using Test, LinearAlgebra, MantleBLAS, Mantle
import KernelInterface as KI
using MantleBLAS: Config, FMA, Coop, launch, choose, bm, bn, bk, smem_bytes, wgsize, legal
include(joinpath(@__DIR__, "execution_choices.jl"))
ExecutionChoiceTests.cpu()
include(joinpath(@__DIR__, "selection_identity.jl"))
SelectionIdentityTests.cpu()
include(joinpath(@__DIR__, "split_partials.jl"))
include(joinpath(@__DIR__, "tuning_cache.jl"))
TuningCacheTests.cpu()
include(joinpath(@__DIR__, "tuning_candidates.jl"))
TuningCandidateTests.cpu()
include(joinpath(@__DIR__, "tuning_measurement.jl"))
TuningMeasurementTests.cpu()
include(joinpath(@__DIR__, "plan_selection.jl"))
PlanSelectionTests.cpu()
include(joinpath(@__DIR__, "layouts.jl"))
LayoutTests.cpu()
include(joinpath(@__DIR__, "shared_swizzles.jl"))
SharedSwizzleTests.cpu()
include(joinpath(@__DIR__, "plans.jl"))
PlanTests.cpu()
PlanTests.host_launch()
include(joinpath(@__DIR__, "pipeline_schedule.jl"))
PipelineScheduleTests.cpu()
include(joinpath(@__DIR__, "reference_pipeline_kernel.jl"))
include(joinpath(@__DIR__, "reference_k16_schedule.jl"))
ReferenceK16ScheduleTests.cpu()
include(joinpath(@__DIR__, "reference_two_buffer_schedule.jl"))
ReferenceTwoBufferScheduleTests.cpu()
include(joinpath(@__DIR__, "ring_schedule.jl"))
RingScheduleTests.cpu()
include(joinpath(@__DIR__, "traversal.jl"))
TraversalTests.cpu()
include(joinpath(@__DIR__, "mapped_matrix_reference.jl"))
MappedMatrixReferenceTests.cpu()
include(joinpath(@__DIR__, "launches.jl"))
LaunchTests.cpu()
include(joinpath(@__DIR__, "copy_address.jl"))
CopyAddressTests.cpu()
include(joinpath(@__DIR__, "guarded_edges.jl"))
GuardedEdgeTests.cpu()
include(joinpath(@__DIR__, "grid_division.jl"))
GridDivisionTests.cpu()
include(joinpath(@__DIR__, "register_tiles.jl"))
RegisterTileTests.cpu()
include(joinpath(@__DIR__, "native_pipeline_codegen.jl"))
@testset "native gfx1151 code generation" begin
    if NativePipelineCodegenTests.supported()
        NativePipelineCodegenTests.cpu()
    else
        @test_skip NativePipelineCodegenTests.supported()
    end
end

"""`C = α A B + β C + bias` on `d` with `cfg` (or the selector's choice), its error relative
to a Float64 reference."""
function gemmerr(d, cfg, M, K, N; tA = false, tB = false, α = 1f0, β = 0f0, Ta = Float32, Tc = Float32, bias = false, static = false, splits = 1, epi = identity)
    Ah = rand(Ta, tA ? (K, M) : (M, K)) .- Ta(0.5); Bh = rand(Ta, tB ? (N, K) : (K, N)) .- Ta(0.5)
    Ch = rand(Tc, M, N) .- Tc(0.5); bh = rand(Float32, M)
    Ad = KI.allocate(d, Ta, size(Ah)); copyto!(Ad, Ah); Bd = KI.allocate(d, Ta, size(Bh)); copyto!(Bd, Bh)
    Cd = KI.allocate(d, Tc, (M, N)); copyto!(Cd, Ch)
    bd = bias ? (x = KI.allocate(d, Float32, (M,)); copyto!(x, bh); x) : nothing
    A = tA ? transpose(Ad) : Ad; B = tB ? transpose(Bd) : Bd
    if cfg === nothing
        gemm!(Cd, A, B; α, β, bias = bd, epi)
    elseif splits == 1
        MantleBLAS.launch!(d, [launch(cfg, Cd, A, B; α, β, bias = bd, static, epi)])
    else
        P = Mantle.splitscratch(Cd, M, N, splits)
        MantleBLAS.launch!(d, [launch(cfg, Cd, A, B; static, splits, partials = P),
            MantleBLAS.reduce_launch(Cd, P; α, β, bias = bd, epi)])
    end
    KI.synchronize(d)
    ref = α .* (Float64.(tA ? Ah' : Ah) * Float64.(tB ? Bh' : Bh)) .+ β .* Float64.(Ch) .+ (bias ? Float64.(bh) : 0.0)
    epi === identity || (ref = epi.(Tc.(ref)))
    maximum(abs.(Float64.(Array(Cd)) .- ref)) / maximum(abs.(ref))
end

fits(d, cfg, T) = (c = Mantle.caps(d); smem_bytes(cfg) <= c.sharedbudget && wgsize(cfg) <= c.workgrouplimit && legal(cfg, T))
cfg(AT, STM, STN, WM, WN, KA, PAD, EXACT, ST) = Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,8,Int32,ST}

# Register tiles swizzle their shared rows instead of padding them (`swizzled_rows`).
const ROW_SWIZZLES = (MantleBLAS.Swizzle(2,0,3), MantleBLAS.Swizzle(2,0,3))
const FMA_CFGS = [cfg(FMA{2,2},2,2,2,2,4,(1,1),true,1), cfg(FMA{2,2},2,2,2,2,4,(1,1),false,1),
                  cfg(FMA{2,2},2,2,2,2,4,ROW_SWIZZLES,true,1), cfg(FMA{2,2},2,2,2,2,4,ROW_SWIZZLES,false,1),
                  cfg(MantleBLAS.OuterFMA{4,4},2,2,2,2,32,(MantleBLAS.Swizzle(3,0,5),MantleBLAS.Swizzle(3,0,5)),false,1),
                  cfg(FMA{4,4},2,2,2,2,8,(1,1),true,1), cfg(FMA{2,2},2,2,2,2,4,(1,1),true,2)]
const COOP_CFGS = [cfg(Coop,4,4,2,2,2,(2,2),true,1), cfg(Coop,4,4,2,2,1,(2,6),true,2),
                   cfg(Coop,4,4,2,2,2,(2,2),false,1), cfg(Coop,2,4,2,2,2,(2,2),true,1),
                   cfg(Coop,3,4,4,2,2,(2,2),true,1), cfg(Coop,3,4,4,2,4,(2,2),true,1)]

function tuningtests(d)
    caps = Mantle.caps(d)
    @testset "tuning includes the measured prefetched tile G=$G" for G in (8,2)
        prefetched = Config{Coop,4,4,2,2,1,(0,1),true,G,Int32,MantleBLAS.Pipeline{1,true,true}}
        for (Ta,Tb) in ((Float16,Float16),(Float32,Float32))
            available = MantleBLAS.tuningcandidates(caps,Ta,Tb)
            supported = MantleBLAS.fitsdevice(prefetched,caps,Ta) && legal(prefetched,Tb)
            @test (prefetched in available) == supported
        end
        tight = Mantle.DeviceCaps(caps;sharedbudget=smem_bytes(prefetched)-1)
        @test prefetched ∉ MantleBLAS.tuningcandidates(tight,Float16,Float16)
    end
    @testset "tuning includes the default" begin
        for T in (Float16,Float32), Tc in (Float16,Float32),
            (m,n,k) in ((1024,1024,1024),(1152,16384,288),(2048,2048,2048)),
            layouts in ((:r,:k),(:k,:r))
            available = MantleBLAS.tuningcandidates(caps,m,n,k,T,T,Tc;layouts)
            @test choose(caps,m,n,k,T,T;Tc,layouts) in available
        end
    end
    T = MantleBLAS.atomfor(caps, Float16, Float16) <: MantleBLAS.Cooperative ? Float16 : Float32
    A = KI.allocate(d, T, (128, 128)); copyto!(A, rand(T, 128, 128))
    B = KI.allocate(d, T, (128, 128)); copyto!(B, rand(T, 128, 128))
    C = KI.allocate(d, Float32, (128, 128)); copyto!(C, fill(7f0, 128, 128))
    pool = filter(c -> MantleBLAS.isexact(c) && 128 % bm(c) == 128 % bn(c) == 128 % bk(c) == 0,
                  MantleBLAS.candidates(caps, T, T))[1:2]
    buffered = filter(c -> MantleBLAS.params(c).ST == 2 && 128 % bm(c) == 128 % bn(c) == 128 % bk(c) == 0,
                      MantleBLAS.tuningcandidates(caps, T, T))
    isempty(buffered) || push!(pool, first(buffered))
    @testset "tuning preserves output" begin
        for output in (C, transpose(C))
            original = Array(C)
            result = tune(output, A, B; configs=pool, rounds=1, target_seconds=0.001, verbose=false)
            expected = MantleBLAS.tuningchoices(pool,caps,128,128,128,T,T;
                guarded_output=MantleBLAS.guardedoutput(Mantle.gemmstrides(output)),
                workgroup_bound_supported=MantleBLAS.supports_workgroup_bound(d))
            @test Array(C) == original
            @test length(result.ranking) == length(expected) && issorted(result.seconds[2:end]) && all(>(0), result.seconds)
            @test Set(result.ranking) == Set(expected)
            @test choose(caps, 128, 128, 128, T, T; ranking=result.ranking) == first(result.ranking).config
            gemm!(output, A, B; ranking=result.ranking); KI.synchronize(d)
            @test Array(output) ≈ Float32.(Array(A)) * Float32.(Array(B)) rtol=1e-5
            if !isempty(buffered)
                previous = Array(output)
                gemm!(output, A, B; β=0.5f0, ranking=(first(buffered),)); KI.synchronize(d)
                @test Array(output) ≈ Float32.(Array(A)) * Float32.(Array(B)) .+ 0.5f0 .* previous rtol=1e-5
            end
        end
    end
end

function outertests(d)
    @testset "outer-product atom" begin
        for (tm,tn,lm,ln) in ((4,8,8,4),(4,8,4,8),(4,4,8,4))
            at = MantleBLAS.OuterProduct{tm,tn,lm,ln}
            c = cfg(at,2,2,2,2,16,(1,1),true,MantleBLAS.Pipeline{1,false,true})
            fits(d,c,Float32) || continue
            m,n,k = bm(c),bn(c),3bk(c)
            for (ta,tb) in ((false,false),(true,false),(false,true),(true,true))
                @test gemmerr(d,c,m,k,n;tA=ta,tB=tb,α=0.7f0,β=-0.3f0,bias=true)<1e-5
            end
            @test gemmerr(d,c,m,0,n;bias=true)<1e-5
            @test gemmerr(d,c,m,k,n;splits=5)<1e-5
            g = MantleBLAS.guardedconfig(c)
            @test gemmerr(d,g,m-3,k-1,n+1;α=0.7f0,β=0.3f0,bias=true)<1e-5
        end
        for (tm, tn, stm, stn, ka, stages) in ((4,4,2,1,16,1), (4,8,2,1,16,1), (4,4,2,2,8,2))
            at = MantleBLAS.OuterFMA{tm,tn}
            c = cfg(at, stm, stn, 2, 2, ka, (1,1), true, stages)
            fits(d, c, Float32) || continue
            m, n, k = bm(c), bn(c), 3bk(c)
            @test gemmerr(d, c, m, k, n) < 1e-5
            @test gemmerr(d, c, m, k, n; α=0.7f0, β=-0.2f0, bias=true) < 1e-5
            @test gemmerr(d, c, m, 0, n; bias=true) < 1e-5
            @test gemmerr(d, c, m, k, n; tA=true, tB=true) < 1e-5
            stages == 1 || continue
            guarded = MantleBLAS.guardedconfig(c)
            @test gemmerr(d, guarded, m+1, k-3, n+7; tA=true, β=0.3f0) < 1e-5
            @test gemmerr(d, guarded, m-3, k+5, n+1; splits=3, α=0.5f0, β=-0.5f0, bias=true) < 1e-5
            @test gemmerr(d, guarded, m+3, k-1, n+5; Ta=Float16, Tc=Float16) < 2e-3
        end
    end
end

function localgemvtests(d)
    caps = Mantle.caps(d)
    (caps.subgroup >= 8 && 256 % caps.subgroup == 0 && caps.workgrouplimit >= 256 &&
     caps.sharedbudget >= 8192 && KI.supports_shuffle(d, Float32)) || return
    policy = MantleBLAS.LocalGemv{8,32,8}()
    @testset "local matrix-vector reduction" begin
        for (T, Tc) in ((Float32,Float32), (Float16,Float16), (Float16,Float32)),
            (m, k) in ((17,0), (17,19), (128,129), (1024,73)), strided in (false,true)
            width = 16 ÷ sizeof(T); mp = cld(m, width) * width
            ah = rand(T,mp,k) .- T(0.5); xh = rand(T,k) .- T(0.5)
            ch = rand(Tc,m) .- Tc(0.5); bh = rand(Float32,m) .- 0.5f0
            off, step = strided ? (3,2) : (1,1)
            xi = off:step:off+step*(k-1); ci = off:step:off+step*(m-1)
            xb = zeros(T,strided ? 2k+3 : k); xb[xi] = xh
            cb = zeros(Tc,strided ? 2m+3 : m); cb[ci] = ch
            A = Mantle.devicearray(d,ah); x = Mantle.devicearray(d,xb)
            C = Mantle.devicearray(d,cb); bias = Mantle.devicearray(d,bh)
            # Raw metadata exercises the kernel's partial rows and strides without
            # depending on support for arbitrary two-dimensional SubArray views.
            args = (C,A,x,bias,abs,policy,Int32(m),Int32(k),Int32(1),Int32(mp),
                    Int32(off),Int32(step),Int32(off),Int32(step),0.7f0,-0.3f0)
            l = MantleBLAS.KernelLaunch(MantleBLAS.gemv_local_kernel!,args,cld(m,8width)*256,256)
            MantleBLAS.launch!(d,[l]); KI.synchronize(d)
            ref = abs.(Tc.(Float64(0.7f0) .* (Float64.(ah[1:m,:]) * Float64.(xh)) .+
                          Float64(-0.3f0) .* Float64.(ch) .+ Float64.(bh)))
            @test Array(C)[ci] ≈ ref rtol=(Tc === Float16 ? 2e-3 : 1e-5) atol=(Tc === Float16 ? 5e-4 : 1e-6)
        end
    end
end

function operandlayouttests(d)
    caps = Mantle.caps(d)
    MantleBLAS.supported(Coop, caps, Float16, Float16) || return
    @testset "operand shared layouts" begin
        for stages in (1,2), (ta,tb) in ((false,false),(true,false),(false,true),(true,true))
            base = cfg(Coop,4,4,2,2,2,(1,1),true,MantleBLAS.Pipeline{stages,true,false})
            layouts = (ta ? :k : :r, tb ? :r : :k)
            c = MantleBLAS.operandconfig(base,caps,Float16,Float16,layouts)
            @test (MantleBLAS.vecdim(c,Val(:A)),MantleBLAS.vecdim(c,Val(:B))) == layouts
            m,n,k = bm(c),bn(c),3bk(c)
            @test gemmerr(d,c,m,k,n;Ta=Float16,Tc=Float16,tA=ta,tB=tb,α=0.7f0,bias=true,epi=abs)<2e-3
            @test gemmerr(d,c,m,k,n;Ta=Float16,tA=ta,tB=tb,static=true)<1e-5
            g = MantleBLAS.guardedconfig(c)
            @test gemmerr(d,g,m-3,k+1,n+1;Ta=Float16,tA=ta,tB=tb,α=0.7f0,β=-0.3f0,bias=true,epi=abs)<1e-5
            if stages == 1
                @test gemmerr(d,c,m,k,n;Ta=Float16,tA=ta,tB=tb,splits=5)<1e-5
                @test gemmerr(d,c,m,0,n;Ta=Float16,tA=ta,tB=tb,bias=true)<1e-5
            end
        end
        # Matching dimensions must not share a cached configuration across layouts.
        for (ta,tb) in ((false,false),(true,false),(false,true),(true,true),(false,false))
            @test gemmerr(d,nothing,256,256,256;Ta=Float16,Tc=Float16,tA=ta,tB=tb)<2e-3
        end
        base = cfg(Coop,4,4,2,2,2,(1,1),true,MantleBLAS.Pipeline{2,true,false})
        tight = Mantle.DeviceCaps(caps;sharedbudget=smem_bytes(base))
        @test MantleBLAS.operandconfig(base,tight,Float16,Float16,(:k,:k)) === base
        both = MantleBLAS.operandconfig(base,tight,Float16,Float16,(:k,:r))
        @test MantleBLAS.vecdim(both,Val(:A)) === :k
        @test smem_bytes(both) <= tight.sharedbudget
        unpadded = cfg(Coop,4,4,2,2,2,(0,1),true,MantleBLAS.Pipeline{1,true,false})
        padded = MantleBLAS.operandconfig(unpadded,caps,Float16,Float16,(:k,:k))
        @test MantleBLAS.params(padded).PAD == (1,1)
        fixed = cfg(FMA{2,2},2,2,2,2,4,(1,1),true,MantleBLAS.OperandLayouts{1,:r,:k})
        @test !legal(fixed,Float32)
        A = transpose(Mantle.devicearray(d,rand(Float16,128,128)))
        B = transpose(Mantle.devicearray(d,rand(Float16,128,128)))
        C = Mantle.devicearray(d,fill(7f0,128,128))
        tuned = tune(C,A,B;configs=(base,),rounds=1,target_seconds=0.001,verbose=false)
        @test all(==(7f0),Array(C))
        @test (MantleBLAS.vecdim(first(tuned.ranking).config,Val(:A)),MantleBLAS.vecdim(first(tuned.ranking).config,Val(:B))) == (:k,:r)
        gemm!(C,A,B;ranking=tuned.ranking);KI.synchronize(d)
        @test Array(C) ≈ Float32.(Array(A))*Float32.(Array(B)) rtol=1e-5
    end
end

function blastests(d)
    caps = Mantle.caps(d)
    @testset "matrix staging alignment" begin
        for pad in ((1,1),(1,2),(2,1))
            c = cfg(Coop,4,4,2,2,2,pad,true,1)
            @test !legal(c,Float16)
            @test !legal(c,Float16;wide=false)
            @test !MantleBLAS.fitsdevice(c,caps,Float16)
        end
    end
    tuningtests(d)
    TuningCandidateTests.gpu(d)
    RingScheduleTests.gpu(d)
    ExecutionChoiceTests.gpu(d)
    SplitPartialTests.gpu(d)
    TuningCacheTests.gpu(d)
    TuningMeasurementTests.gpu(d)
    if ReferencePipelineKernelTests.supported(d)
        ReferencePipelineKernelTests.gpu(d)
    else
        @test_skip ReferencePipelineKernelTests.supported(d)
    end
    if ReferenceK16ScheduleTests.supported(d)
        ReferenceK16ScheduleTests.gpu(d,ReferencePipelineKernelTests.check)
    else
        @test_skip ReferenceK16ScheduleTests.supported(d)
    end
    if ReferenceTwoBufferScheduleTests.supported(d)
        ReferenceTwoBufferScheduleTests.gpu(d,ReferencePipelineKernelTests.check)
    else
        @test_skip ReferenceTwoBufferScheduleTests.supported(d)
    end
    if RegisterTileTests.supported(d)
        RegisterTileTests.gpu(d)
    else
        @test_skip RegisterTileTests.supported(d)
    end
    PlanSelectionTests.gpu(d)
    PlanTests.gpu(d)
    CopyAddressTests.gpu(d)
    GuardedEdgeTests.gpu(d, PlanTests.checkcase)
    TraversalTests.gpu(d,MappedMatrixReferenceTests.gpu_case)
    MappedMatrixReferenceTests.gpu(d)
    outertests(d)
    localgemvtests(d)
    operandlayouttests(d)
    @testset "flexible matrix atoms" begin
        for AT in (MantleBLAS.Cooperative{64,64,16}, MantleBLAS.Cooperative{32,32,32})
            MantleBLAS.supported(AT, caps, Float16, Float16) || continue
            c = cfg(AT, 1, 1, 2, 2, 2, (2,2), true, 1)
            fits(d, c, Float16) || continue
            m,n,k = bm(c),bn(c),3bk(c)
            @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,α=0.5f0,bias=true) < 2e-3
            @test gemmerr(d,c,m,k,n; Ta=Float16,tA=true,tB=true) < 1e-5
            @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,splits=3) < 2e-3
            guarded = MantleBLAS.guardedconfig(c)
            if fits(d,guarded,Float16)
                @test gemmerr(d,guarded,m-1,k+3,n+1; Ta=Float16,α=0.5f0,β=-0.3f0,bias=true) < 1e-5
            end
        end
    end
    @testset "staged matrix output" begin
        # A non-power-of-two fragment and subgroup count exercise batched copies.
        odd = cfg(MantleBLAS.Cooperative{48,64,16},1,1,3,1,3,(2,2),true,1)
        if MantleBLAS.fitsdevice(odd,caps,Float16)
            @test gemmerr(d,odd,bm(odd),3bk(odd),bn(odd); Ta=Float16,Tc=Float16,bias=true,epi=abs) < 2e-3
        end
        for AT in (MantleBLAS.Cooperative{64,64,16}, MantleBLAS.Cooperative{64,32,16})
            MantleBLAS.supported(AT, caps, Float16, Float16) || continue
            for stages in (1,2)
                c = cfg(AT,1,1,2,2,2,(2,2),true,stages)
                fits(d,c,Float16) || continue
                m,n,k = bm(c),bn(c),3bk(c)
                @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,α=-0.5f0,bias=true,epi=abs) < 2e-3
                @test gemmerr(d,c,m,0,n; Ta=Float16,Tc=Float16,bias=true,epi=abs) < 2e-3
                @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,tA=true,tB=true,static=true) < 2e-3
            end
            c = cfg(AT,1,1,2,2,2,(2,2),true,1)
            m,n,k = bm(c),bn(c),3bk(c)
            Ah,Bh = rand(Float16,m,k),rand(Float16,k,n)
            A,B = Mantle.devicearray(d,Ah),Mantle.devicearray(d,Bh)
            backing = Mantle.devicearray(d,fill(Float16(-7),m*n+8))
            C = reshape(view(backing,2:m*n+1),m,n)
            @test_throws ArgumentError launch(c,C,A,B)
            gemm!(C,A,B;ranking=(c,));KI.synchronize(d)
            @test Array(C) ≈ Float16.(Float32.(Ah)*Float32.(Bh)) rtol=2e-3
            @test all(==(-7),Array(backing)[[1;m*n+2:m*n+8]])
        end
        narrow = cfg(MantleBLAS.Cooperative{64,64,16},1,1,1,2,1,(2,2),true,1)
        if MantleBLAS.fitsdevice(narrow,caps,Float16)
            @test gemmerr(d,narrow,3bm(narrow),3bk(narrow),2bn(narrow); Ta=Float16,Tc=Float16,α=-0.5f0,bias=true) < 2e-3
        end
    end
    @testset "packed staging pipeline boundaries" begin
        for ka in (1,2)
            c = cfg(MantleBLAS.Cooperative{64,64,16},1,1,2,2,ka,(1,1),true,1)
            MantleBLAS.fitsdevice(c,caps,Float16) || continue
            m,n,k = bm(c),bn(c),bk(c)
            @test gemmerr(d,c,m,0,n;Ta=Float16,Tc=Float16,bias=true) < 2e-3
            @test gemmerr(d,c,m,k,n;Ta=Float16,Tc=Float16,tA=true) < 2e-3
            @test gemmerr(d,c,m,2k,n;Ta=Float16,Tc=Float16,tB=true) < 2e-3
            @test gemmerr(d,c,m,k,n;Ta=Float16,Tc=Float16,splits=4) < 2e-3
        end
    end
    @testset "explicit staging policy" begin
        c = cfg(Coop,3,4,4,2,4,(0,1),true,MantleBLAS.Pipeline{1,true,true})
        if MantleBLAS.fitsdevice(c,caps,Float16)
            for k in (0,64,128,192)
                @test gemmerr(d,c,192,k,128;Ta=Float16,Tc=Float16,bias=true,tA=true,tB=true) < 2e-3
            end
            @test gemmerr(d,c,192,64,128;Ta=Float16,Tc=Float16,splits=4) < 2e-3
        end
        c = cfg(Coop,2,2,2,2,2,(1,1),true,MantleBLAS.Pipeline{1,true,true})
        g = MantleBLAS.guardedconfig(c)
        if MantleBLAS.fitsdevice(g,caps,Float16)
            @test gemmerr(d,g,65,37,71;Ta=Float16,Tc=Float16,β=0.5f0,bias=true) < 2e-3
            @test gemmerr(d,c,64,64,64;Ta=Float16,Tc=Float16,tA=true) < 2e-3
        end
    end
    @testset "FMA atom" begin
        for c in FMA_CFGS
            fits(d, c, Float32) || continue
            M, N, K = 2bm(c), 2bn(c), 3bk(c)
            @test gemmerr(d, c, M, K, N) < 1e-5
            @test gemmerr(d, c, M, K, N; bias = true, α = 0.5f0) < 1e-5
            if !c.parameters[8]   # guarded: ragged extents, transposes, β
                @test gemmerr(d, c, 193, 97, 257) < 1e-5
                @test gemmerr(d, c, 384, 64, 384; tA = true, tB = true, α = 1.5f0, β = -0.5f0) < 1e-5
                @test gemmerr(d, c, 300, 130, 200; Ta = Float16, Tc = Float16) < 2e-3
            end
        end
    end
    @testset "capability matrix shapes" begin
        atoms = unique(MantleBLAS.atomof.(MantleBLAS.candidates(caps, Float16, Float16)))
        for AT in atoms
            AT <: MantleBLAS.Cooperative || continue
            c = cfg(AT, 4, 4, 2, 2, 2, (2,2), false, 1)
            fits(d, c, Float16) || continue
            @test gemmerr(d, c, 129, 65, 73; Ta = Float16, α = 0.5f0, β = 0.25f0, bias = true) < 1e-5
            @test gemmerr(d, c, 128, 128, 128; Ta = Float16, Tc = Float16, tA = true, tB = true) < 2e-3
            @test gemmerr(d, c, 128, 128, 128; Ta = Float16, α = 0.5f0, bias = true) < 1e-5
        end
    end
    # cooperative matrices: only where the selector would use them
    if MantleBLAS.atomfor(caps, Float16, Float16) === Coop
        @testset "cooperative-matrix atom" begin
            for c in COOP_CFGS
                fits(d, c, Float16) || continue
                M, N, K = 2bm(c), 2bn(c), 3bk(c)
                @test gemmerr(d, c, M, K, N; Ta = Float16) < 1e-5
                @test gemmerr(d, c, M, K, N; Ta = Float16, Tc = Float16, bias = true, α = 0.5f0) < 2e-3
                if !c.parameters[8]
                    @test gemmerr(d, c, 576, 2304, 4096; Ta = Float16) < 1e-4
                    @test gemmerr(d, c, 300, 130, 200; Ta = Float16, β = 0.25f0) < 1e-5
                    @test gemmerr(d, c, 256, 200, 256; Ta = Float16, tA = true, tB = true) < 1e-5
                end
            end
        end
    end
    @testset "selection" begin
        unknown = Mantle.DeviceCaps(false, 0, 64, 0, 65536, 1024, 0, 0)
        conservative = choose(unknown, 2048, 2048, 2048, Float32, Float32)
        @test (bm(conservative), bn(conservative), bk(conservative)) == (64, 64, 32)
        large = cfg(Coop, 3, 4, 4, 2, 4, (2,6), true, 1)
        tight = Mantle.DeviceCaps(true, 16, 32, 32, smem_bytes(large), 1024, 1, 32)
        guarded, _ = MantleBLAS.executionconfig(large, tight, 192, 128, 64, Float16, Float16, true)
        @test !MantleBLAS.isexact(guarded)
        @test smem_bytes(guarded) <= tight.sharedbudget
        @test gemmerr(d, nothing, 512, 256, 512) < 1e-5
        @test gemmerr(d, nothing, 193, 97, 257; β = 0.5f0) < 1e-5
        @test gemmerr(d, nothing, 576, 2304, 1024; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 129, 33, 65; Ta = Float16, Tc = Float16, bias = true) < 2e-3
        if caps.subgroup == 32 && caps.cores > 0
            @test gemmerr(d, nothing, 896, 768, 896; α=0.7f0, β=-0.3f0, bias=true) < 1e-5
            @test gemmerr(d, nothing, 768, 512, 1024) < 1e-5
        end
        if caps.subgroup >= 64 && MantleBLAS.supported(Coop, caps, Float16, Float16)
            measured = Mantle.DeviceCaps(caps; cores=96)
            for (m,n,k,ta,tb,beta) in ((512,512,512,false,false,0f0),
                    (640,640,256,true,false,0.3f0),(896,512,768,false,true,-0.2f0),
                    (1024,1024,1024,true,true,0f0))
                layouts = (ta ? :k : :r, tb ? :r : :k)
                short = choose(measured,m,n,k,Float16,Float16;Tc=Float16,layouts)
                @test (bm(short),bn(short)) == (64,64)
                @test MantleBLAS.splitsfor(short,measured,m,n,k) == 1
                @test gemmerr(d,nothing,m,k,n;Ta=Float16,Tc=Float16,tA=ta,tB=tb,
                              α=0.7f0,β=beta,bias=true,epi=abs) < 2e-3
            end
            # Ragged, narrow, and long-K products retain the existing policies.
            for shape in ((513,512,512),(64,4096,512),(1024,1024,2048))
                @test !MantleBLAS.short64product(measured,shape...)
            end
            @test gemmerr(d,nothing,1152,288,2048;Ta=Float16,Tc=Float16,
                          α=0.7f0,bias=true,epi=abs) < 2e-3
            @test gemmerr(d,nothing,1024,256,2048;Ta=Float16,Tc=Float16,
                          β=0.3f0,bias=true) < 2e-3
        end
        if MantleBLAS.supported(MantleBLAS.Cooperative{64,64,16}, caps, Float16, Float16)
            measured = Mantle.DeviceCaps(caps; cores = 48)
            half = choose(measured, 1024, 1024, 1024, Float16, Float16; Tc = Float16)
            mixed = choose(measured, 1024, 1024, 1024, Float16, Float16; Tc = Float32)
            @test MantleBLAS.packed_staging(half)
            @test MantleBLAS.prefetch_staging(half)
            @test MantleBLAS.packed_staging(mixed)
            @test !MantleBLAS.prefetch_staging(mixed)
            @test gemmerr(d, nothing, 256, 64, 256; Ta = Float16, Tc = Float16, β = 0.5f0, bias = true) < 2e-3
            # Short products with enough output tiles use one pass; exercise its
            # normal and guarded epilogues through the public selector.
            @test gemmerr(d, nothing, 512, 512, 512; Ta = Float16, Tc = Float16, tB = true) < 2e-3
            @test gemmerr(d, nothing, 512, 256, 512; Ta = Float16, Tc = Float32,
                          tA = true, α = 0.7f0, β = -0.3f0, bias = true) < 1e-4
            for (m,n,k,ta,tb,beta) in ((576,1024,1024,false,false,0f0),
                    (512,512,1024,true,false,0.3f0),(896,512,768,false,true,-0.2f0),
                    (4096,64,512,true,true,0f0),(64,4096,512,false,false,0f0))
                layouts = (ta ? :k : :r, tb ? :r : :k)
                short = choose(measured,m,n,k,Float16,Float16;Tc=Float16,layouts)
                @test MantleBLAS.splitsfor(short,measured,m,n,k) == 1
                @test gemmerr(d,nothing,m,k,n;Ta=Float16,Tc=Float16,tA=ta,tB=tb,
                              α=0.7f0,β=beta,bias=true) < 2e-3
            end
            # A larger output already fills the device with the existing tile.
            @test MantleBLAS.atomof(half) === MantleBLAS.Cooperative{32,64,16}
            for (ta,tb) in ((true,false),(false,true),(true,true))
                layouts = (ta ? :k : :r, tb ? :r : :k)
                transposed = choose(measured, 576, 2048, 512, Float16, Float16; Tc=Float16, layouts)
                @test (MantleBLAS.vecdim(transposed, Val(:A)), MantleBLAS.vecdim(transposed, Val(:B))) == layouts
                @test gemmerr(d, nothing, 576, 512, 2048; Ta=Float16, Tc=Float16,
                              tA=ta, tB=tb, α=0.7f0, bias=true) < 2e-3
                # An explicit ranking keeps its tile despite the layout preference.
                base = choose(measured, 576, 2048, 512, Float16, Float16; Tc=Float16)
                ranked = choose(measured, 576, 2048, 512, Float16, Float16; Tc=Float16, layouts, ranking=(base,))
                @test ranked == MantleBLAS.operandconfig(base, measured, Float16, Float16, layouts)
                tight = Mantle.DeviceCaps(measured;sharedbudget=16384)
                @test smem_bytes(choose(tight, 576, 2048, 512, Float16, Float16; Tc=Float16, layouts)) <= tight.sharedbudget
            end
            @test gemmerr(d, nothing, 576, 512, 2048; Ta=Float16, Tc=Float16,
                          tA=true, α=0.7f0, β=-0.3f0, bias=true) < 2e-3
        end
    end
    @testset "dimensions and output strides" begin
        A = KI.allocate(d, Float16, (128, 128)); copyto!(A, rand(Float16, 128, 128))
        B = KI.allocate(d, Float16, (128, 64)); copyto!(B, rand(Float16, 128, 64))
        storage = KI.allocate(d, Float32, (64, 128))
        C = transpose(storage)
        gemm!(C, A, B); KI.synchronize(d)
        @test Array(C) ≈ Float32.(Array(A)) * Float32.(Array(B)) rtol=1e-5
        @test_throws DimensionMismatch gemm!(storage, A, B)
        @test_throws DimensionMismatch gemm!(C, A, transpose(B))
        E = KI.allocate(d, Float32, (0, 64))
        @test gemm!(E, KI.allocate(d, Float32, (0, 128)), B) === E
        too_large = cfg(FMA{2,2}, 2, 2, 2, 2, 4, (caps.sharedbudget, 1), false, 1)
        @test_throws ArgumentError launch(too_large, C, A, B)
    end
    @testset "split K" begin
        @test MantleBLAS.splitsfor(COOP_CFGS[1], caps, 4096, 4096, 4096) == 1
        small = cfg(Coop, 2, 2, 2, 2, 2, (2,2), true, 1)
        fewcores = Mantle.DeviceCaps(true, 16, 32, 32, 65536, 1024, 48, 32)
        @test MantleBLAS.splitsfor(small, fewcores, 4096, 64, 4096) == 3
        # few output tiles, long K: the selector splits K into fp32 partial planes
        @test gemmerr(d, nothing, 1024, 4096, 64) < 1e-5
        @test gemmerr(d, nothing, 1000, 3000, 40; α = 0.5f0, β = -1f0, bias = true) < 1e-5
        @test gemmerr(d, nothing, 1024, 4096, 64; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 1000, 3000, 40; Ta = Float16, Tc = Float16, β = 0.5f0) < 2e-3
    end
    @testset "empty K ranges and static dimensions" begin
        for AT in (FMA{2,2}, Coop), static in (false, true), stages in (1, 2)
            AT === Coop && MantleBLAS.atomfor(caps, Float16, Float16) !== Coop && continue
            T = AT === Coop ? Float16 : Float32
            c = cfg(AT, 2, 2, 2, 2, 4, (2,2), true, stages)
            fits(d, c, T) || continue
            M, N, K = bm(c), bn(c), bk(c)
            @test gemmerr(d, c, M, 0, N; Ta = T, bias = true, static) < 1e-5
            @test gemmerr(d, c, M, K, N; Ta = T, static) < 1e-5
            if stages == 1
                # More splits than K blocks: unused planes must be zero, with no loads.
                @test gemmerr(d, c, M, K, N; Ta = T, static, splits = 4) < 1e-5
            end
        end
    end
    @testset "matrix-vector" begin
        @test gemmerr(d, nothing, 4096, 4096, 1) < 1e-5
        @test gemmerr(d, nothing, 1000, 777, 1; α = 2f0, β = 0.5f0, bias = true) < 1e-5
        @test gemmerr(d, nothing, 2048, 1500, 1; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 1000, 300, 1; Ta = Float16, Tc = Float16, bias = true) < 2e-3
        @test gemmerr(d, nothing, 1001, 300, 1) < 1e-5            # column stride not 16 bytes: GEMM path
        @test gemmerr(d, nothing, 300, 1000, 1; tA = true) < 1e-5 # row-major A: GEMM path
    end
end

# Every platform device, plus native backends whose optional packages are loaded.
# Retain all Vulkan devices rather than reducing the suite to its default adapter.
@testset "MantleBLAS" begin
    ds = Mantle.Device[Mantle.Device(info.index) for info in Mantle.devices()]
    for backend in Mantle.eachbackend()
        d = Mantle.Device(backend)
        any(x -> typeof(Mantle.syncbackend(x)) === typeof(Mantle.syncbackend(d)), ds) || push!(ds,d)
    end
    @testset "$(typeof(Mantle.syncbackend(d))): $(Mantle.devicename(d))" for d in ds
        blastests(d)
    end
end
