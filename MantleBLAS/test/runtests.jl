# `Pkg.test` on Julia 1.12 forces bounds checks (1.13's no longer does): every kernel gets an
# exception flag and its branches. The kernel shape checks measure the compile `gemm!` gets,
# so the suite runs again without them.
if Base.JLOptions().check_bounds == 1
    run(`$(Base.julia_cmd()) --check-bounds=auto --project=$(Base.active_project()) $(@__FILE__) $ARGS`)
    exit()
end
using Test, LinearAlgebra, MantleBLAS, Mantle
import Shaders
import KernelInterface as KI
using MantleBLAS: Coop, launch, bm, bn, bk, wgsize
include(joinpath(@__DIR__, "testsupport.jl"))
using .TestSupport
include(joinpath(@__DIR__, "derivation.jl"))
DerivationTests.cpu()
include(joinpath(@__DIR__, "execution_choices.jl"))
ExecutionChoiceTests.cpu()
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
include(joinpath(@__DIR__, "convolution.jl"))
ConvolutionTests.cpu()
include(joinpath(@__DIR__, "graph_launches.jl"))
include(joinpath(@__DIR__, "native_pipeline_codegen.jl"))
@testset "native gfx1151 code generation" begin
    if NativePipelineCodegenTests.supported()
        NativePipelineCodegenTests.cpu()
    else
        @test_skip NativePipelineCodegenTests.supported()
    end
end

"""`C = α A B + β C + bias` on `d` with `plan` (or the selector's choice), its error relative
to a Float64 reference."""
function gemmerr(d, plan, M, K, N; tA = false, tB = false, α = 1f0, β = 0f0, Ta = Float32, Tc = Float32, bias = false, static = false, splits = 1, epi = identity)
    Ah = rand(Ta, tA ? (K, M) : (M, K)) .- Ta(0.5); Bh = rand(Ta, tB ? (N, K) : (K, N)) .- Ta(0.5)
    Ch = rand(Tc, M, N) .- Tc(0.5); bh = rand(Float32, M)
    Ad = KI.allocate(d, Ta, size(Ah)); copyto!(Ad, Ah); Bd = KI.allocate(d, Ta, size(Bh)); copyto!(Bd, Bh)
    Cd = KI.allocate(d, Tc, (M, N)); copyto!(Cd, Ch)
    bd = bias ? (x = KI.allocate(d, Float32, (M,)); copyto!(x, bh); x) : nothing
    A = tA ? transpose(Ad) : Ad; B = tB ? transpose(Bd) : Bd
    if plan === nothing
        gemm!(Cd, A, B; α, β, bias = bd, epi)
    elseif splits == 1
        MantleBLAS.launch!(d, [launch(plan, Cd, A, B; α, β, bias = bd, static, epi)])
    else
        P = Mantle.splitscratch(Cd, M, N, splits)
        MantleBLAS.launch!(d, [launch(plan, Cd, A, B; static, splits, partials = P),
            MantleBLAS.reduce_launch(Cd, P; α, β, bias = bd, epi)])
    end
    KI.synchronize(d)
    ref = α .* (Float64.(tA ? Ah' : Ah) * Float64.(tB ? Bh' : Bh)) .+ β .* Float64.(Ch) .+ (bias ? Float64.(bh) : 0.0)
    epi === identity || (ref = epi.(Tc.(ref)))
    maximum(abs.(Float64.(Array(Cd)) .- ref)) / maximum(abs.(ref))
end

"Whether the device has a subgroup matrix instruction of `AT` for half inputs."
matrices(caps, AT) = Mantle.supports(caps, Mantle.MatrixShape(Float16, Float32, MantleBLAS.atom_m(AT), MantleBLAS.atom_n(AT),
                                                           MantleBLAS.atom_k(AT), Mantle.SubgroupScope()))
"The plan of a tile of `STM x STN` atoms `AT` in `WM x WN` subgroups, `KA` deep, on `d`'s facts."
plan(d, AT, STM, STN, WM, WN, KA; exact = true, kwargs...) =
    testplan(testtile(AT, STM, STN, WM, WN, KA; exact, facts = Mantle.caps(d)), Mantle.caps(d); kwargs...)
register(d) = MantleBLAS.register_atom(MantleBLAS.register_lanes(Mantle.caps(d)))

function tuningtests(d)
    caps = Mantle.caps(d)
    @testset "tuning includes the default" begin
        for T in (Float16, Float32), Tc in (Float16, Float32), (m, n, k) in ((256, 256, 256), (129, 65, 33)), t in (false, true)
            A = KI.allocate(d, T, t ? (k, m) : (m, k)); B = KI.allocate(d, T, (k, n)); C = KI.allocate(d, Tc, (m, n))
            a = t ? transpose(A) : A
            pool, untuned = MantleBLAS.tuningpool(d, C, a, B, m, n, k)
            @test untuned in pool && untuned == MantleBLAS.selectexecution(d, C, a, B, m, n, k)
        end
    end
    T = matrices(caps, Coop) ? Float16 : Float32
    A = KI.allocate(d, T, (128, 128)); copyto!(A, rand(T, 128, 128))
    B = KI.allocate(d, T, (128, 128)); copyto!(B, rand(T, 128, 128))
    C = KI.allocate(d, Float32, (128, 128)); copyto!(C, fill(7f0, 128, 128))
    buffered = T === Float16 ? plan(d, Coop, 2, 2, 2, 2, 2; stages = (1, 0)) : plan(d, register(d), 1, 1, 2, 2, 16; stages = (2, 1))
    @testset "tuning preserves output" begin
        for output in (C, transpose(C))
            # The plans derived for this output (a transposed C takes edge stores), and the
            # two-buffer plan where it runs this output. Plans of different types: a vector
            # of one plan type cannot take the buffered one.
            pool = Any[MantleBLAS.derive(MantleBLAS.GemmOperation(output, A, B), caps)[1:min(2, end)]...]
            runs = fits(buffered, caps) && !isempty(MantleBLAS.tuningchoices((buffered,), d, output, A, B, 128, 128, 128))
            runs && push!(pool, buffered)
            original = Array(C)
            result = tune(output, A, B; configs=pool, rounds=1, target_seconds=0.001, verbose=false)
            expected = MantleBLAS.tuningchoices(pool, d, output, A, B, 128, 128, 128)
            @test Array(C) == original
            @test length(result.ranking) == length(expected) && issorted(result.seconds[2:end]) && all(>(0), result.seconds)
            @test Set(result.ranking) == Set(expected)
            @test MantleBLAS.selectexecution(d, output, A, B, 128, 128, 128; ranking=result.ranking) == first(result.ranking)
            gemm!(output, A, B; ranking=result.ranking); KI.synchronize(d)
            @test Array(output) ≈ Float32.(Array(A)) * Float32.(Array(B)) rtol=1e-5
            if runs
                previous = Array(output)
                gemm!(output, A, B; β=0.5f0, ranking=(ExecutionChoice(buffered, 1),)); KI.synchronize(d)
                @test Array(output) ≈ Float32.(Array(A)) * Float32.(Array(B)) .+ 0.5f0 .* previous rtol=1e-5
            end
        end
    end
end

function outertests(d)
    caps = Mantle.caps(d)
    @testset "outer-product atom" begin
        for (tm,tn,lm,ln) in ((4,8,8,4),(4,8,4,8),(4,4,8,4))
            at = MantleBLAS.OuterProduct{tm,tn,lm,ln}
            c = plan(d, at, 2, 2, 2, 2, 16; stages = (1, 1))
            fits(c, caps) || continue
            t = MantleBLAS.plan_tile(c)
            m,n,k = bm(t),bn(t),3bk(t)
            for (ta,tb) in ((false,false),(true,false),(false,true),(true,true))
                @test gemmerr(d,c,m,k,n;tA=ta,tB=tb,α=0.7f0,β=-0.3f0,bias=true)<1e-5
            end
            @test gemmerr(d,c,m,0,n;bias=true)<1e-5
            @test gemmerr(d,c,m,k,n;splits=5)<1e-5
            g = plan(d, at, 2, 2, 2, 2, 16; exact = false)
            @test gemmerr(d,g,m-3,k-1,n+1;α=0.7f0,β=0.3f0,bias=true)<1e-5
        end
        for (tm, tn, stm, stn, ka, stages) in ((4,4,2,1,16,(1,1)), (4,8,2,1,16,(1,1)), (4,4,2,2,8,(2,1)))
            c = plan(d, MantleBLAS.OuterProduct{tm,tn,8,8}, stm, stn, 2, 2, ka; stages)
            fits(c, caps) || continue
            t = MantleBLAS.plan_tile(c)
            m, n, k = bm(t), bn(t), 3bk(t)
            @test gemmerr(d, c, m, k, n) < 1e-5
            @test gemmerr(d, c, m, k, n; α=0.7f0, β=-0.2f0, bias=true) < 1e-5
            @test gemmerr(d, c, m, 0, n; bias=true) < 1e-5
            @test gemmerr(d, c, m, k, n; tA=true, tB=true) < 1e-5
            MantleBLAS.plan_buffers(c) == 1 || continue
            guarded = plan(d, MantleBLAS.OuterProduct{tm,tn,8,8}, stm, stn, 2, 2, ka; exact = false)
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

# An opaque matrix tile's shared minor dimensions follow its inputs' contiguous ones.
function operandlayouttests(d)
    caps = Mantle.caps(d)
    matrices(caps, Coop) || return
    @testset "operand shared layouts" begin
        for stages in ((1,1),(1,0),(2,1)), (ta,tb) in ((false,false),(true,false),(false,true),(true,true))
            layouts = (ta ? :k : :r, tb ? :r : :k)
            c = plan(d, Coop, 4, 4, 2, 2, 2; layouts, stages)
            fits(c, caps) || continue
            @test (MantleBLAS.vecdim(c,:A),MantleBLAS.vecdim(c,:B)) == layouts
            t = MantleBLAS.plan_tile(c)
            m,n,k = bm(t),bn(t),3bk(t)
            @test gemmerr(d,c,m,k,n;Ta=Float16,Tc=Float16,tA=ta,tB=tb,α=0.7f0,bias=true,epi=abs)<2e-3
            @test gemmerr(d,c,m,k,n;Ta=Float16,tA=ta,tB=tb,static=true)<1e-5
            g = plan(d, Coop, 4, 4, 2, 2, 2; exact = false, layouts)
            @test gemmerr(d,g,m-3,k+1,n+1;Ta=Float16,tA=ta,tB=tb,α=0.7f0,β=-0.3f0,bias=true,epi=abs)<1e-5
            if MantleBLAS.plan_buffers(c) == 1
                @test gemmerr(d,c,m,k,n;Ta=Float16,tA=ta,tB=tb,splits=5)<1e-5
                @test gemmerr(d,c,m,0,n;Ta=Float16,tA=ta,tB=tb,bias=true)<1e-5
            end
        end
        # Matching dimensions must not share a selection across layouts.
        for (ta,tb) in ((false,false),(true,false),(false,true),(true,true),(false,false))
            @test gemmerr(d,nothing,256,256,256;Ta=Float16,Tc=Float16,tA=ta,tB=tb)<2e-3
        end
    end
end

function blastests(d)
    caps = Mantle.caps(d)
    tuningtests(d)
    TuningCandidateTests.gpu(d)
    RingScheduleTests.gpu(d)
    ExecutionChoiceTests.gpu(d)
    SplitPartialTests.gpu(d)
    TuningCacheTests.gpu(d)
    TuningMeasurementTests.gpu(d)
    DerivationTests.gpu(d)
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
            matrices(caps, AT) || continue
            c = plan(d, AT, 1, 1, 2, 2, 2)
            fits(c, caps) || continue
            t = MantleBLAS.plan_tile(c)
            m,n,k = bm(t),bn(t),3bk(t)
            @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,α=0.5f0,bias=true) < 2e-3
            @test gemmerr(d,c,m,k,n; Ta=Float16,tA=true,tB=true) < 1e-5
            MantleBLAS.plan_buffers(c) == 1 && @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,splits=3) < 2e-3
            guarded = plan(d, AT, 1, 1, 2, 2, 2; exact = false)
            if fits(guarded, caps)
                @test gemmerr(d,guarded,m-1,k+3,n+1; Ta=Float16,α=0.5f0,β=-0.3f0,bias=true) < 1e-5
            end
        end
    end
    @testset "staged matrix output" begin
        # A non-power-of-two fragment and subgroup count exercise batched copies.
        if matrices(caps, MantleBLAS.Cooperative{48,64,16})
            odd = plan(d, MantleBLAS.Cooperative{48,64,16}, 1, 1, 3, 1, 3; stages = (0, 1))
            fits(odd, caps) && @test gemmerr(d,odd,bm(MantleBLAS.plan_tile(odd)),3bk(MantleBLAS.plan_tile(odd)),bn(MantleBLAS.plan_tile(odd));
                                             Ta=Float16,Tc=Float16,bias=true,epi=abs) < 2e-3
        end
        for AT in (MantleBLAS.Cooperative{64,64,16}, MantleBLAS.Cooperative{64,32,16})
            matrices(caps, AT) || continue
            for stages in ((0,1),(2,1))
                c = plan(d, AT, 1, 1, 2, 2, 2; stages)
                fits(c,caps) || continue
                t = MantleBLAS.plan_tile(c)
                m,n,k = bm(t),bn(t),3bk(t)
                @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,α=-0.5f0,bias=true,epi=abs) < 2e-3
                @test gemmerr(d,c,m,0,n; Ta=Float16,Tc=Float16,bias=true,epi=abs) < 2e-3
                @test gemmerr(d,c,m,k,n; Ta=Float16,Tc=Float16,tA=true,tB=true,static=true) < 2e-3
            end
            c = plan(d, AT, 1, 1, 2, 2, 2; stages = (0,1))
            t = MantleBLAS.plan_tile(c)
            m,n,k = bm(t),bn(t),3bk(t)
            Ah,Bh = rand(Float16,m,k),rand(Float16,k,n)
            A,B = Mantle.devicearray(d,Ah),Mantle.devicearray(d,Bh)
            backing = Mantle.devicearray(d,fill(Float16(-7),m*n+8))
            C = reshape(view(backing,2:m*n+1),m,n)
            @test_throws MantleBLAS.UnsupportedPlan launch(c,C,A,B)
            gemm!(C,A,B;ranking=(c,));KI.synchronize(d)
            @test Array(C) ≈ Float16.(Float32.(Ah)*Float32.(Bh)) rtol=2e-3
            @test all(==(-7),Array(backing)[[1;m*n+2:m*n+8]])
        end
    end
    @testset "register tiles" begin
        for (exact, ka) in ((true, 8), (false, 8), (true, 32))
            c = plan(d, register(d), 2, 2, 2, 2, ka; exact)
            fits(c, caps) || continue
            t = MantleBLAS.plan_tile(c)
            M, N, K = 2bm(t), 2bn(t), 3bk(t)
            @test gemmerr(d, c, M, K, N) < 1e-5
            @test gemmerr(d, c, M, K, N; bias = true, α = 0.5f0) < 1e-5
            if !exact   # guarded: ragged extents, transposes, β
                @test gemmerr(d, c, 193, 97, 257) < 1e-5
                @test gemmerr(d, c, 384, 64, 384; tA = true, tB = true, α = 1.5f0, β = -0.5f0) < 1e-5
                @test gemmerr(d, c, 300, 130, 200; Ta = Float16, Tc = Float16) < 2e-3
            end
        end
    end
    @testset "capability matrix shapes" begin
        for s in Shaders.matrix_shapes(caps)
            s.ab === Float16 && s.acc === Float32 && s.scope isa Mantle.SubgroupScope || continue
            AT = MantleBLAS.Cooperative{s.M,s.N,s.K}
            c = plan(d, AT, 4, 4, 2, 2, 2; exact = false)
            fits(c, caps) || continue
            @test gemmerr(d, c, 129, 65, 73; Ta = Float16, α = 0.5f0, β = 0.25f0, bias = true) < 1e-5
            @test gemmerr(d, c, 128, 128, 128; Ta = Float16, Tc = Float16, tA = true, tB = true) < 2e-3
            @test gemmerr(d, c, 128, 128, 128; Ta = Float16, α = 0.5f0, bias = true) < 1e-5
        end
    end
    @testset "selection" begin
        @test gemmerr(d, nothing, 512, 256, 512) < 1e-5
        @test gemmerr(d, nothing, 193, 97, 257; β = 0.5f0) < 1e-5
        @test gemmerr(d, nothing, 576, 2304, 1024; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 129, 33, 65; Ta = Float16, Tc = Float16, bias = true) < 2e-3
        @test gemmerr(d, nothing, 896, 768, 896; α=0.7f0, β=-0.3f0, bias=true) < 1e-5
        @test gemmerr(d, nothing, 768, 512, 1024) < 1e-5
        for (m,n,k,ta,tb,beta) in ((512,512,512,false,false,0f0), (640,640,256,true,false,0.3f0),
                                   (896,512,768,false,true,-0.2f0), (1024,1024,1024,true,true,0f0))
            @test gemmerr(d,nothing,m,k,n;Ta=Float16,Tc=Float16,tA=ta,tB=tb,α=0.7f0,β=beta,bias=true,epi=abs) < 2e-3
        end
        @test gemmerr(d,nothing,1152,288,2048;Ta=Float16,Tc=Float16,α=0.7f0,bias=true,epi=abs) < 2e-3
        @test gemmerr(d,nothing,576,512,2048;Ta=Float16,Tc=Float16,tA=true,α=0.7f0,β=-0.3f0,bias=true) < 2e-3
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
        too_large = plan(d, register(d), 2, 2, 2, 2, 16; exact = false)
        small = Mantle.DeviceCaps(caps; sharedbudget = MantleBLAS.shared_bytes(too_large) - 1)
        @test MantleBLAS.plan_refusal(too_large, C, A, B, 1, small, 0f0) !== nothing
    end
    @testset "split K" begin
        fewcores = Mantle.DeviceCaps(true, 16, 32, 32, 65536, 1024, 48, 32)
        small = testplan(testtile(Coop, 2, 2, 2, 2, 2; facts = fewcores), fewcores; stages=(1,1))
        @test MantleBLAS.splitsfor(small, fewcores, 4096, 64, 4096) == 3
        @test MantleBLAS.splitsfor(small, fewcores, 4096, 4096, 4096) == 1
        # few output tiles, long K: the selector splits K into fp32 partial planes
        @test gemmerr(d, nothing, 1024, 4096, 64) < 1e-5
        @test gemmerr(d, nothing, 1000, 3000, 40; α = 0.5f0, β = -1f0, bias = true) < 1e-5
        @test gemmerr(d, nothing, 1024, 4096, 64; Ta = Float16) < 1e-4
        @test gemmerr(d, nothing, 1000, 3000, 40; Ta = Float16, Tc = Float16, β = 0.5f0) < 2e-3
    end
    @testset "empty K ranges and static dimensions" begin
        for AT in (register(d), Coop), static in (false, true), stages in ((0,1), (2,1))
            AT === Coop && !matrices(caps, Coop) && continue
            T = AT === Coop ? Float16 : Float32
            c = plan(d, AT, 2, 2, 2, 2, AT === Coop ? 2 : 16; stages)
            fits(c, caps) || continue
            t = MantleBLAS.plan_tile(c)
            M, N, K = bm(t), bn(t), bk(t)
            @test gemmerr(d, c, M, 0, N; Ta = T, bias = true, static) < 1e-5
            @test gemmerr(d, c, M, K, N; Ta = T, static) < 1e-5
            if MantleBLAS.plan_buffers(c) == 1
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
        if applicable(Mantle.pool, d)
            GraphLaunchTests.run(d)
            ConvolutionTests.gpu(d)
        end
    end
end
