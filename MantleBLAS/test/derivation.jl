module DerivationTests
using Test, Mantle, MantleBLAS, Shaders
import KernelInterface as KI
import MantleBLAS as MB
using Mantle: DeviceCaps
using ..TestSupport

selected(caps, M, N, K; Ta=Float16, Tc=Float32, a=RecordedMatrix{Ta}((M, K)), b=RecordedMatrix{Ta}((K, N))) =
    MB.selectexecution(RecordedDevice(caps), RecordedMatrix{Tc}((M, N)), a, b, M, N, K)

function cpu()
    caps = recordedcaps()
    shapes = ((1024,1024,1024), (2048,2048,2048), (4096,4096,4096), (4096,4096,256), (1024,1024,4096))

    # Before the derivation, a Vulkan device with opaque cooperative matrices ran Config
    # kernels: defaultplans refused it Tensile's K32 plan (no mapped loads, no scheduling
    # barrier). It now gets the K32 tile with shared tiles an opaque fragment loads: K minor
    # for both operands, rows padded by 128 bits (IREE), no swizzle. With A's rows minor (its
    # input's), RADV read each A fragment as 16 single 16-bit loads (128 `ds_load_u16_d16`
    # per 128x128x32 step on gfx1151, 2026-12-09). A's copy loads along its input's rows and
    # gathers eight K values per row, so each thread stores whole 16-byte shared vectors.
    # Its operand fragments load at their phase into one slot: a slot per phase kept two
    # phases' fragments live, 311 VGPRs before scheduling and 57 spilled on RADV, at 47-72%
    # of rocBLAS (2026-12-09, before ae0710b1).
    @testset "opaque matrices without a scheduling barrier: K-minor padded tiles, one slot" begin
        for name in (:hp, :legion), shape in shapes
            plan = selected(caps[name], shape...).config
            @test plan isa MB.GemmPlan
            @test !MB.mapped_matrix(plan)
            @test MB.atom_contract(MB.mma_atom(plan.matrix)) === MB.StridedOperands()
            p = MB.params(MB.plan_tile(plan))
            @test (p.AT, p.STM, p.STN, p.WM, p.WN, p.KA, p.L, p.EXACT) == (MB.Coop, 4, 4, 2, 2, 2, 32, true)
            @test plan.copy_a.destination === plan.copy_b.destination === MB.Layout((128, 32), (32 + 8, 1))
            @test MB.copy_access_metadata(plan.copy_a).direction === :r && MB.copy_width(plan.copy_a) == 4
            @test MB.copy_access_metadata(plan.copy_b).direction === :k && MB.copy_width(plan.copy_b) == 8
            @test MB.shared_stores(plan.copy_a, 8)[2] == MB.shared_stores(plan.copy_b, 8)[2] == 8
            @test MB.pipeline_params(plan.pipeline) == (depth = 1, store_stage = 1, phases = 2, operand_slots = 1)
        end
        # Transposed inputs: the copies load along them, B's gathering.
        plan = selected(caps.hp, 1024, 1024, 1024; a = rowmajor(Float16, (1024, 1024)), b = rowmajor(Float16, (1024, 1024))).config
        @test plan.copy_a.destination === plan.copy_b.destination === MB.Layout((128, 32), (32 + 8, 1))
        @test MB.copy_access_metadata(plan.copy_a).direction === :k && MB.copy_access_metadata(plan.copy_b).direction === :r
        # The padded rows read one 16x16 fragment's 16-byte rows without bank conflicts.
        stride = 2 * maximum(MB.layout_stride(plan.copy_a.destination))
        @test MB.bank_conflicts([stride * r for r in 0:15], 16) == 1
    end

    # Tensile's K32 solution with one operand slot behind its scheduling barrier: the plan
    # ROCm ran before the derivation (reference_plan(depth=32, group=2, stagger=0)), its
    # paired A and padded B tiles literally.
    @testset "known register layout with a scheduling barrier: Tensile's K32 one-slot plan" begin
        for shape in shapes
            plan = selected(caps.rocm, shape...).config
            @test MB.mapped_matrix(plan)
            @test plan.copy_a.destination === MB.Layout(((4,16,2),(2,16)), ((1024,2,32),(1,64)))
            @test plan.copy_b.destination === MB.compose_layout(MB.BlockPad(64,8), MB.Layout((128,32),(32,1)))
            @test MB.pipeline_params(plan.pipeline) == (depth = 1, store_stage = 1, phases = 2, operand_slots = 1)
            @test MB.traversal_params(plan.traversal) == (group = 2, stagger = 0, stagger_stride = 0)
            @test MB.plan_storage(plan) == (4096, 4608)
        end
        # Without the barrier the same layouts load one phase ahead (Tensile's PrefetchLocalRead=1).
        unbarred = DeviceCaps(caps.rocm; scheduling_barrier = false)
        plan = selected(unbarred, 4096, 4096, 4096).config
        @test MB.mapped_matrix(plan)
        @test MB.pipeline_params(plan.pipeline).operand_slots == 2
        # Transposed inputs are not Tensile's NN problem: the opaque derivation applies.
        @test !MB.mapped_matrix(selected(caps.rocm, 1024, 1024, 1024; a = rowmajor(Float16, (1024, 1024))).config)
    end

    @testset "every derived plan is valid for its facts" begin
        ops = [MB.GemmOperation(M, N, K, T, T, Tc, layouts, g) for (M, N, K) in (shapes..., (1000, 999, 77), (64, 64, 8192), (33, 4096, 4096))
               for (T, Tc) in ((Float16, Float32), (Float16, Float16), (Float32, Float32)) for layouts in ((:r,:k), (:k,:r)) for g in (false, true)]
        for name in (:hp, :legion, :rocm), op in ops
            facts = caps[name]
            for plan in MB.derive(op, facts)
                @test MB.validated_plan(Val(plan))
                @test MB.shared_bytes(plan) <= facts.sharedbudget
                @test MB.wgsize(MB.plan_tile(plan)) <= facts.workgrouplimit
                @test !MB.mapped_matrix(plan) || facts.mapped_matrix
                # An unsplit exact opaque matrix tile stores C directly: only where C allows it.
                p = MB.params(MB.plan_tile(plan))
                @test !(p.AT <: MB.Cooperative && p.EXACT && !MB.mapped_matrix(plan) && op.guarded_output &&
                        MB.splitsfor(plan, facts, op.M, op.N, op.K) == 1)
            end
        end
    end

    # A guarded register tile keeps Tensile's DepthU 16. With IREE's K tile, gcd(300, 16) = 4,
    # a matrix-vector product through GEMM (N = 1) on 64-lane subgroups left B's copy 32
    # vectors for 128 threads, and no register tile was derived (RADV, 2026-12-09).
    @testset "skinny unaligned products derive a register tile" begin
        for name in (:hp, :legion, :rocm), (M, N, K, layouts) in ((1001, 1, 300, (:r, :k)), (300, 1, 1000, (:k, :k)))
            plans = MB.derive(MB.GemmOperation(M, N, K, Float32, Float32, Float32, layouts, true), caps[name])
            @test !isempty(plans) && all(p -> MB.validated_plan(Val(p)), plans)
            @test MB.bk(MB.plan_tile(first(plans))) == 16
        end
    end

    @testset "IREE's MMA schedule rules" begin
        # Large-GEMM seeds over a 16x16x16 intrinsic: 2x2 subgroups of 4x4 tiles, K 32.
        s = MB.optimal_schedule((4096, 4096, 4096), (16, 16, 16), MB.MMASeeds(4, 16, 32))
        @test (s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, s.k_tiles) == (2, 2, 4, 4, 2)
        # The seeds halve until the workgroups fill the cores, except for small GEMMs.
        @test MB.adjust_seeds(MB.MMASeeds(4, 16, 32), (512, 512, 512), (16, 16, 16), 40).tiles == 4
        @test MB.adjust_seeds(MB.MMASeeds(4, 16, 32), (512, 512, 512), (16, 16, 16), 0).tiles == 16
        @test MB.gemm_size(1, 1, 1) === :small && MB.gemm_size(4096, 4096, 4096) === :large
        @test MB.padded_problem((1000, 999, 77)) == (1024, 1024, 96)
        @test MB.padded_problem((20, 129, 33)) == (20, 256, 64)
        # A K-aligned intrinsic comes first; then the larger operand area.
        @test MB.intrinsic_before((1024, 1024, 24), (16, 16, 8), (16, 16, 16))
        @test MB.intrinsic_before((1024, 1024, 1024), (16, 16, 16), (16, 8, 16))
        # Shared memory: IREE's multi-buffer factor of a depth and store stage.
        @test MB.multibuffer_bytes(100, 0, 0) == 100 && MB.multibuffer_bytes(100, 1, 1) == 100 &&
              MB.multibuffer_bytes(100, 1, 0) == 200 && MB.multibuffer_bytes(100, 2, 1) == 200
        # The numeric shared extent is the derived layout's cosize.
        for contract in (MB.StridedOperands(), MB.ScalarOperands()), contiguous in (:r, :k), T in (Float16, Float32)
            @test MB.shared_tile_elements(contract, 128, 32, contiguous, T) ==
                  MB.storage_extent(MB.shared_tile(contract, 128, 32, contiguous, T))
        end
    end

    # Untuned selection derives on every call; nothing is cached per device.
    @testset "selection is cheap" begin
        for name in (:hp, :legion, :rocm), shape in ((1024,1024,1024), (1000,999,77))
            selected(caps[name], shape...)
            @test minimum(@elapsed(selected(caps[name], shape...)) for _ in 1:50) < 1e-4
        end
    end
end

# A slot per phase gives every phase its own fragment variables (`MultiplyBody.names`): the
# next phase's fragments load before the current phase's products (Tensile's
# PrefetchLocalRead), and with one name per fragment they overwrote the fragments those
# products read (relative error 0.37 for this register tile on llvmpipe).
function gpu(d)
    facts = Mantle.caps(d)
    @testset "a slot per phase keeps each phase's fragments" begin
        L = MB.register_lanes(facts); AT = MB.register_atom(L)
        tile = MB.GemmTile{AT,2,2,2,2,16,L,true,Int32}
        pipeline = MB.PipelinePlan(; depth = 1, store_stage = 1, phases = 16, operand_slots = 16)
        plan = MB.derived_plan(tile, MB.ScalarOperands(), Val((:r, :k)), Float32, Float32, pipeline, MB.TraversalPlan(group = 8))
        M, N, K = MB.bm(tile), MB.bn(tile), 4MB.bk(tile)
        Ah = rand(Float32, M, K) .- 0.5f0; Bh = rand(Float32, K, N) .- 0.5f0
        A = Mantle.devicearray(d, Ah); B = Mantle.devicearray(d, Bh); C = Mantle.devicearray(d, zeros(Float32, M, N))
        gemm!(C, A, B; ranking = (ExecutionChoice(plan, 1),)); KI.synchronize(d)
        ref = Float64.(Ah) * Float64.(Bh)
        @test maximum(abs.(Float64.(Array(C)) .- ref)) / maximum(abs.(ref)) < 1e-5
    end
end
end
