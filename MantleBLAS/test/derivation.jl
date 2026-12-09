module DerivationTests
using Test, Mantle, MantleBLAS, Shaders
import KernelInterface as KI
import MantleBLAS as MB
using Mantle: DeviceCaps
using ..TestSupport

# The derived choice: a tuned one of the package's table would take its place in selection.
selected(caps, M, N, K; Ta=Float16, Tc=Float32, a=RecordedMatrix{Ta}((M, K)), b=RecordedMatrix{Ta}((K, N))) =
    MB.derivedexecution(RecordedDevice(caps), RecordedMatrix{Tc}((M, N)), a, b)

function cpu()
    caps = recordedcaps()
    shapes = ((1024,1024,1024), (2048,2048,2048), (4096,4096,4096), (4096,4096,256), (1024,1024,4096))

    # IREE's SPIR-V cooperative-matrix config and pipeline (out/mantleblas/derive/iree-rules.md
    # 1.3-1.9, 2.2-2.4, 3.1, 3.7, 5.1): 4 subgroups, K two intrinsics deep, the M x N tiles
    # per subgroup of the problem's size class (16 large, 8 medium), not adjusted to the
    # cores; two buffers (depth 1, store stage 0) in the MLIR pipeliner's order; workgroups
    # in C's order. Shared tiles keep each input's minor dimension, rows padded by 128 bits.
    # A phase's fragments load at the phase into one slot: two slots kept 311 VGPRs live
    # before scheduling and spilled 57 on RADV for the 128x128 tile. Before (ae0710b1): one
    # buffer, 16 tiles at every size and tile order 2, chosen by measurement.
    @testset "opaque matrices: IREE's cooperative-matrix tile and pipeline" begin
        for name in (:hp, :legion), shape in shapes
            plan = selected(caps[name], shape...).config
            @test plan isa MB.GemmPlan
            @test !MB.mapped_matrix(plan)
            @test MB.atom_contract(MB.mma_atom(plan.matrix)) === MB.StridedOperands()
            p = MB.params(MB.plan_tile(plan))
            large = MB.gemm_size(shape...) === :large
            @test (p.AT, p.STM, p.STN, p.WM, p.WN, p.KA, p.L, p.EXACT) == (MB.Coop, large ? 4 : 2, 4, 2, 2, 2, 32, true)
            R = MB.bm(MB.plan_tile(plan))
            @test plan.copy_a.destination === MB.Layout((R, 32), (1, R + 8))
            @test plan.copy_b.destination === MB.Layout((128, 32), (32 + 8, 1))
            @test MB.pipeline_params(plan.pipeline) == (depth = 1, store_stage = 0, phases = 2, operand_slots = 1)
            @test MB.pipeline_order(plan.pipeline) === :pipeliner && MB.plan_buffers(plan) == 2
            @test MB.traversal_params(plan.traversal) == (group = 1, stagger = 0, stagger_stride = 0)
        end
        # Transposed inputs: the minor dimensions follow them, so the copies stay 16 bytes wide.
        plan = selected(caps.hp, 1024, 1024, 1024; a = rowmajor(Float16, (1024, 1024)), b = rowmajor(Float16, (1024, 1024))).config
        @test plan.copy_a.destination === MB.Layout((64, 32), (32 + 8, 1))
        @test plan.copy_b.destination === MB.Layout((128, 32), (1, 128 + 8))
        @test MB.copy_width(plan.copy_a) == MB.copy_width(plan.copy_b) == 8
        # The padded rows read one 16x16 fragment's 16-byte rows without bank conflicts.
        for (layout, rows) in ((plan.copy_a.destination, 16), (plan.copy_b.destination, 16))
            stride = 2 * maximum(MB.layout_stride(layout))
            @test MB.bank_conflicts([stride * r for r in 0:rows-1], 16) == 1
        end
    end

    # Tensile's K32 solution 99 with one operand slot behind its scheduling barrier: its paired
    # A and padded B tiles literally, its one buffer, ScheduleIterAlg 3, WorkGroupMapping 8 and
    # StaggerU 32 (iree-rules.md 3.3, 5.3); its two-buffer alternative is solution 71.
    @testset "known register layout with a scheduling barrier: Tensile's K32 one-slot plan" begin
        for shape in shapes
            plan = selected(caps.rocm, shape...).config
            @test MB.mapped_matrix(plan)
            @test plan.copy_a.destination === MB.Layout(((4,16,2),(2,16)), ((1024,2,32),(1,64)))
            @test plan.copy_b.destination === MB.compose_layout(MB.BlockPad(64,8), MB.Layout((128,32),(32,1)))
            @test MB.pipeline_params(plan.pipeline) == (depth = 1, store_stage = 1, phases = 2, operand_slots = 1)
            @test MB.pipeline_order(plan.pipeline) === :tensile
            @test MB.traversal_params(plan.traversal) == (group = 8, stagger = 32, stagger_stride = 256)
            @test MB.plan_storage(plan) == (4096, 4608)
        end
        op = MB.GemmOperation(4096, 4096, 4096, Float16, Float16, Float32, (:r, :k), false)
        two = MB.other_stage(first(MB.plan_specs(op, caps.rocm)), op, caps.rocm)
        @test MB.shared_buffers(two.pipeline) == 2
        @test MB.traversal_params(two.traversal) == (group = 1, stagger = 0, stagger_stride = 0)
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
        s = MB.optimal_schedule((4096, 4096, 4096), (16, 16, 16), MB.matrix_seeds((4096, 4096, 4096)))
        @test (s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, s.k_tiles) == (2, 2, 4, 4, 2)
        # Medium: 2x4 tiles; the seeds by size class with the SPIR-V path's subgroups and K tiles.
        s = MB.optimal_schedule((1024, 1024, 1024), (16, 16, 16), MB.matrix_seeds((1024, 1024, 1024)))
        @test (s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, s.k_tiles) == (2, 2, 2, 4, 2)
        @test MB.matrix_seeds((1, 1, 1)) == MB.MMASeeds(4, 2, 2, 0)
        # K elements, where given, take precedence over the K tile count.
        @test MB.optimal_schedule((4096, 4096, 4096), (16, 16, 16), MB.MMASeeds(4, 16, 2, 64)).k_tiles == 4
        # Register tiles' seeds halve until the workgroups fill the cores, except for small GEMMs.
        @test MB.adjust_seeds(MB.MMASeeds(4, 16, 0, 32), (512, 512, 512), (16, 16, 16), 40).tiles == 4
        @test MB.adjust_seeds(MB.MMASeeds(4, 16, 0, 32), (512, 512, 512), (16, 16, 16), 0).tiles == 16
        # Padding only where the padded buffers fit (GPUReduceBankConflicts): a 64x128x128
        # fp16 tile fills 48 KiB unpadded and runs without pipelining, unpadded there.
        tile = MB.GemmTile{MB.Coop,2,4,2,2,8,32,true,Int32}
        for (facts, pads) in ((caps.legion, false), (caps.hp, true))
            pipeline, padded = MB.pipeline_rule(MB.StridedOperands(), tile, (:k, :k), facts, 4096)
            @test MB.pipeline_params(pipeline).depth == 0 && padded == pads
        end
        # The MLIR pipeliner's schedules hold for one buffer and for rings.
        for buffers in 1:3, phases in (1, 2, 4), slots in unique((1, phases))
            @test MB.pipeliner_schedule(; buffers, phases, rows = 2, columns = 3, copies_a = 2, copies_b = 1,
                                        operand_slots = slots) isa MB.PipelineSchedule
        end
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
        for contract in (MB.StridedOperands(), MB.ScalarOperands()), contiguous in (:r, :k), T in (Float16, Float32), padded in (true, false)
            @test MB.shared_tile_elements(contract, 128, 32, contiguous, T, padded) ==
                  MB.storage_extent(MB.shared_tile(contract, 128, 32, contiguous, T, padded))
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
    # The MLIR pipeliner's order (products, then the copies of the tile ahead) through one
    # buffer and through rings, every tile count from one through four.
    @testset "the pipeliner's order computes the product" begin
        L = MB.register_lanes(facts)
        tile = testtile(MB.register_atom(L), 2, 2, 1, 1, 16; facts)
        for (depth, store) in ((1, 1), (1, 0), (2, 0)), slots in (1, 16)
            plan = testplan(tile, (depth, store, slots); order = :pipeliner)
            fits(plan, facts) || continue
            for tiles in 1:4
                M, N, K = MB.bm(tile), MB.bn(tile), tiles * MB.bk(tile)
                Ah = rand(Float32, M, K) .- 0.5f0; Bh = rand(Float32, K, N) .- 0.5f0
                A = Mantle.devicearray(d, Ah); B = Mantle.devicearray(d, Bh); C = Mantle.devicearray(d, zeros(Float32, M, N))
                gemm!(C, A, B; ranking = (ExecutionChoice(plan, 1),)); KI.synchronize(d)
                ref = Float64.(Ah) * Float64.(Bh)
                @test maximum(abs.(Float64.(Array(C)) .- ref)) / maximum(abs.(ref)) < 1e-5
            end
        end
    end
    @testset "a slot per phase keeps each phase's fragments" begin
        L = MB.register_lanes(facts); AT = MB.register_atom(L)
        tile = MB.GemmTile{AT,2,2,2,2,16,L,true,Int32}
        pipeline = MB.PipelinePlan(; depth = 1, store_stage = 1, phases = 16, operand_slots = 16, order = :tensile)
        plan = MB.derived_plan(tile, MB.ScalarOperands(), Val((:r, :k)), Float32, Float32, pipeline, MB.TraversalPlan(group = 8), Val(true))
        M, N, K = MB.bm(tile), MB.bn(tile), 4MB.bk(tile)
        Ah = rand(Float32, M, K) .- 0.5f0; Bh = rand(Float32, K, N) .- 0.5f0
        A = Mantle.devicearray(d, Ah); B = Mantle.devicearray(d, Bh); C = Mantle.devicearray(d, zeros(Float32, M, N))
        gemm!(C, A, B; ranking = (ExecutionChoice(plan, 1),)); KI.synchronize(d)
        ref = Float64.(Ah) * Float64.(Bh)
        @test maximum(abs.(Float64.(Array(C)) .- ref)) / maximum(abs.(ref)) < 1e-5
    end
end
end
