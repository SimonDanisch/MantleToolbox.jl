# Every kernel is derived: `derive(operation, facts)` turns an operation and the device's
# facts (`Mantle.caps(dev)`, a `Shaders.DeviceCaps`) into a few plans, valid by
# construction, the first of them the default. Each layer applies the rules of one
# reference, keyed by a fact:
#   atoms and contracts   the device's matrix shapes, `mapped_matrix`, subgroup widths
#   shared layouts        the copy atoms on both sides (CuTe, IREE, Tensile, CUTLASS SIMT)
#   schedule              `sharedbudget` (IREE's pipelining), `scheduling_barrier` (Tensile)
#   tile                  IREE's MMA schedule for opaque atoms, Tensile's solution for
#                         known layouts and register tiles, from `subgroup`,
#                         `coopmatsubgroup`, `sharedbudget`, `workgrouplimit`, `cores`
# No rule throws a plan away for a device: a rule that does not apply derives another.

"""
    GemmOperation(M, N, K, Ta, Tb, Tc, layouts, guarded_output)
    GemmOperation(C, A, B; β = 0)

What a plan computes: `C[M,N] = A[M,K] B[K,N]` with element types `Ta`, `Tb`, `Tc`, the
inputs' contiguous dimensions `layouts` (A's `:r` (m) or `:k`, B's `:k` or `:r` (n), as
[`inputlayouts`](@ref) reads them) and whether C needs edge stores (`guarded_output`: β is
not zero or C's columns are not 16-byte aligned).
"""
struct GemmOperation
    M::Int
    N::Int
    K::Int
    Ta::DataType
    Tb::DataType
    Tc::DataType
    layouts::NTuple{2,Symbol}
    guarded_output::Bool
end
function GemmOperation(C, A, B; β=0f0)
    M, N, K = checkdims(C, A, B)
    GemmOperation(M, N, K, eltype(A), eltype(B), eltype(C), inputlayouts(A, B), guardedoutput(gemmstrides(C), β))
end

# ── shared layouts (layout algebra over the copy atoms on both sides) ────────

"""IREE's bank-conflict padding of a promoted operand tile, `bankConflictReductionPaddingBits`
= 128 (SPIRV/KernelConfig.h 55, applied by GPUReduceBankConflicts, SPIRV/Passes.cpp 431-435
and 531-535, and counted by `getTileBytes`, KernelConfig.cpp 482-490), in elements of `T`.
CUTLASS's SIMT builder pads its K-major tiles the same way (sm100_simt_builder.inl, smem
alignment offset), the only conflict reduction an affine opaque fragment load allows."""
padding_elements(::Type{T}) where {T} = 128 ÷ (8 * sizeof(T))

"""
    shared_tile(contract, extent, depth, contiguous, T, padded) -> Layout

The shared tile, in elements of its (row, K) coordinates, of an operand with `extent` rows
(M or N) and `depth` K:

- [`StridedOperands`](@ref): IREE's promotion of the operand's tile (SPIRVTileAndPromote.cpp
  83-103, `allocateWorkgroupMemory`, Utils/GPUUtils.cpp 236-266): a workgroup allocation of
  the tile's shape with the identity layout, so its minor dimension is the input's
  `contiguous` one (`:r` or `:k`). The cooperative load of a fragment reads it row-major
  where that is K and column-major (transposed) where it is the rows (MLIR VectorToGPU
  `isFirstResultLastMapDimension`, VectorToGPU.cpp 410-450; GPUToSPIRV/WmmaOpsToSPIRV.cpp
  386-388);
- [`ScalarOperands`](@ref) read vectors along M and N, so the minor dimension is the rows'
  (CUTLASS SIMT's MN-major tiles).

`padded`: the minor dimension padded by [`padding_elements`](@ref), IREE's
GPUReduceBankConflicts (Common/GPU/GPUReduceBankConflicts.cpp 40-80), which pads where the
padded buffers fit the shared memory (170-186; [`pipeline_rule`](@ref)).

A K-minor A tile for an M-contiguous input (8-byte vectors along M, eight gathered into
each 16-byte K vector) turned RADV's 16 single 16-bit reads per A fragment into four 8-byte
ones, and ran 9-13% slower on gfx1151 (1024^3 20.9 against 22.9 TFLOPS, 1024x1024x4096
22.5 against 24.9; 2026-12-09).
"""
function shared_tile(::AffineMatrixOperands, extent, depth, contiguous, ::Type{T}, padded::Bool) where {T}
    pad = padded ? padding_elements(T) : 0
    contiguous === :r ? Layout((extent, depth), (1, extent + pad)) : Layout((extent, depth), (depth + pad, 1))
end
shared_tile(::ScalarOperands, extent, depth, contiguous, ::Type{T}, padded::Bool) where {T} =
    Layout((extent, depth), (1, extent + (padded ? padding_elements(T) : 0)))
"""The shared tile's minor dimension for an input whose contiguous dimension is `contiguous`."""
shared_minor(::AffineMatrixOperands, contiguous) = contiguous
shared_minor(::ScalarOperands, contiguous) = :r

"""Elements the shared tile of [`shared_tile`](@ref) spans, its cosize: rows of the minor
extent, padded between them where `padded`."""
function shared_tile_elements(contract, extent, depth, contiguous, ::Type{T}, padded::Bool) where {T}
    pad = padded ? padding_elements(T) : 0
    shared_minor(contract, contiguous) === :r ? depth * (extent + pad) - pad : extent * (depth + pad) - pad
end
"""Shared bytes one buffer of a tile's operands takes, by the layout rule."""
shared_tile_bytes(contract, tile, layouts, padded::Bool) = (T = stagingtype(tile);
    (shared_tile_elements(contract, bm(tile), bk(tile), layouts[1], T, padded) +
     shared_tile_elements(contract, bn(tile), bk(tile), layouts[2], T, padded)) * sizeof(T))

"""
    copy_plan(tile, contract, layouts, inputs, padded) -> (copy_a, copy_b)

The copies of a strided or register-tile plan: each operand's shared tile by
[`shared_tile`](@ref), its copy walking the input's contiguous dimension first in 16-byte
vectors ([`operand_copy`](@ref)), the repetitions addressed by Tensile's rule
([`global_read_offsets`](@ref)).
"""
function copy_plan(tile, contract, layouts, inputs, padded::Bool)
    T = stagingtype(tile)
    da = shared_tile(contract, bm(tile), bk(tile), layouts[1], T, padded)
    db = shared_tile(contract, bn(tile), bk(tile), layouts[2], T, padded)
    global_read_offsets((operand_copy(tile, :A, inputs[1], da; order=layouts[1]),
                         operand_copy(tile, :B, inputs[2], db; order=layouts[2])), sharedwidth(tile))
end

"""
    known_layout_copies(tile) -> (copy_a, copy_b)

The copies of Tensile's WMMA solution with mapped operands (rocBLAS solutions 55 and 99:
MT 128x128, DepthU 16 or 32, four wave32 subgroups of 4x4 16x16 atoms), its shared layouts
following the WMMA register layout: A's fragment registers hold two consecutive K values of
a row, B's rows are padded 16 bytes per 128 (LdsPadB, LdsBlockSizePerPadB).
"""
function known_layout_copies(tile)
    p = params(tile); depth = bk(tile)
    (p.AT, p.STM, p.STN, p.WM, p.WN, p.L) == (Coop, 4, 4, 2, 2, 32) && depth in (16, 32) ||
        throw(UnsupportedPlan("known-layout copies exist for Tensile's 128x128 WMMA tile, 16 or 32 deep"))
    width = depth ÷ 4
    rows = known_layout_rows()
    # The copies: 128 threads in 32-lane subgroups, each copying `width` consecutive
    # elements along the operand's contiguous dimension (rows of A, K of B).
    # A: lanes and subgroups take K columns 4 apart (K16), or 2 and 8 apart (K32); the
    # repetitions take the others: every thread copies the two K values of a pair in
    # consecutive repetitions, so it can store whole shared vectors of the paired A
    # layout below (K32; K16 stores them one element at a time, see its store atom).
    athreads = Layout(depth == 16 ? (32,4) : (16,8))
    acopy = tiled_copy((128, depth == 16 ? Layout(4,4) : Layout((2,4),(2,8))), athreads, Layout(width,1),
                       subgroup_shape(athreads, p.L))
    # B: a subgroup's lanes take a row's K vectors first, then 8 consecutive rows; the
    # subgroups take rows 32 apart and the repetitions the rows between.
    bthreads = Layout((32,4),(4,1))
    bcopy = tiled_copy((Layout((8,4),(1,32)), depth), bthreads, Layout(width,32), subgroup_shape(bthreads, p.L))
    # A matrix fragment register holds two consecutive K values of one row. Shared A
    # keeps them together, so one 32-bit shared read fills a register: rocBLAS keeps A
    # row-contiguous and fills the halves with two 16-bit reads that complete in order
    # without a wait, but a compiler that tracks registers, not halves, waits between
    # them (LLVM on gfx1151: 32 waits per K16 step). Each fragment's 32 rows (row
    # 64w + 4c + f: wave w, lane c, fragment f) get their own block of 32·depth
    # elements, K pairs 64 apart inside it, so the reads of one fragment's registers
    # are the nearest ones to merge: element (r, k) at 32·depth·f + 2c + 32w + k%2 +
    # 64(k÷2). With row-adjacent fragments LLVM merged the four fragments' registers
    # into one 128-bit read per lane and moved them apart, spilling the K32 loop.
    # Rows in storage order (f, c, w) are the modes of the row permutation's inverse;
    # the storage order is (K pair half, c, w, K pair, f).
    shared_a = make_ordered_layout((layout_shape(right_inverse(rows)), (2, depth ÷ 2)), ((5,2,3),(1,4)))
    # Shared B holds rows of K; fragment rows are read 16 bytes at a time, rows 2
    # apart. Padding every 128 bytes by 16 bytes spreads them over the banks.
    shared_b = compose_layout(BlockPad(64,8), Layout((128,depth),(depth,1)))
    load = GlobalLoad(width; alignment_bytes=2width, bounds=copy_bounds(p.EXACT))
    # Shared memory, not registers, interleaves the K16 tile's A pairs: 16 single-element
    # stores replaced 12 v_mov_b16 and 5 stores per tile, +1.6% at 1024x1024x4096 and +1.9%
    # at 1024^3 on gfx1151, where the loop runs at the speed of its VALU work (16 extra
    # FMAs per tile cost 2.5%). K32 keeps the register pairs: its 32 element stores per
    # tile ran 1.2% below 24 moves and 7 stores at 4096x4096x256.
    a = CopyPlan(copy_ownership(acopy, (128,depth)), operand_source((128,depth)), shared_a, load,
                 SharedStore(depth == 16 ? 1 : nothing))
    b = CopyPlan(copy_ownership(bcopy, (128,depth)), operand_source((128,depth)), shared_b, load)
    global_read_offsets((a, b), sharedwidth(tile))
end
# The tiled MMA computes C^T = B^T A^T. A subgroup interleaves its four fragments'
# rows (tiled row c + 16f + 64w is row 4c + f + 64w) and pairs its columns (tiled
# column c + 16f + 64w is column 2c + f%2 + 64(f÷2) + 32w).
known_layout_rows() = Layout((16,4,2),(4,1,64))
known_layout_columns() = Layout((16,(2,2),2),(2,(1,64),32))
known_layout_mma(tile) = TiledMMA(MatrixAtom(Coop; transposed=true, contract=MappedOperands());
    subgroups=(2,2), atoms=(4,4,params(tile).KA), permutation=(known_layout_rows(), known_layout_columns()))

"""
    build_plan(tile, contract, layouts, inputs, pipeline, traversal, padded) -> GemmPlan

The plan of a derived tile: its copies and shared layouts by the contract's layout rule
(`padded` by [`shared_tile`](@ref)'s rule), its tiled MMA, pipeline and traversal. Mapped
operands take Tensile's known layouts and place two buffers at Tensile's pointer-swap
offsets.
"""
function build_plan(tile, contract::Union{AffineMatrixOperands,ScalarOperands}, layouts, inputs, pipeline, traversal, padded)
    a, b = copy_plan(tile, contract, layouts, inputs, padded)
    p = params(tile)
    mma = TiledMMA(MatrixAtom(p.AT; contract); subgroups=(p.WM,p.WN), atoms=(p.STM,p.STN,p.KA))
    GemmPlan(tile, a, b; matrix=mma, pipeline, traversal)
end
function build_plan(tile, ::MappedOperands, layouts, inputs, pipeline, traversal, padded)
    a, b = known_layout_copies(tile)
    extents = (storage_extent(a.destination), storage_extent(b.destination))
    buffers = shared_buffers(pipeline)
    buffers in (1, 2) || throw(UnsupportedPlan("known-layout plans place one or two shared buffers"))
    GemmPlan(tile, a, b; matrix=known_layout_mma(tile), pipeline, traversal,
             storage_elements=buffers == 1 ? extents : pointer_swap_arena(extents))
end
# The layout algebra derives a plan once per specification, when this method specializes;
# calls return it as a constant.
@generated derived_plan(::Type{T}, ::C, ::Val{L}, ::Type{Ta}, ::Type{Tb}, ::P, ::R, ::Val{D}) where {T,C,L,Ta,Tb,P,R,D} =
    build_plan(T, C.instance, L, (Ta, Tb), P.instance, R.instance, D)

# ── schedule (pipeline depth, store stage, order, operand slots) ──────────────

"""
    pipeline_defaults(contract) -> (depth, store_stage, order)

The software pipelining a tile starts from, in the terms of the reference its contract
follows:
- opaque matrix fragments, IREE's cooperative-matrix pipeline: depth 1 with store stage 0
  (`defaultCoopMatrixSoftwarePipelineDepth/StoreStage`, SPIRV/KernelConfig.h 31-32; the AMD
  and NVIDIA configurations keep them, AMDConfig.cpp 25-26), two buffers
  (`GPUMultiBufferingPass{pipelineDepth + 1}`, SPIRV/Passes.cpp 424-427), in the MLIR
  pipeliner's order (473-482);
- register tiles, IREE's SIMT matmul pipeline: depth 1 with store stage 1
  (`defaultSimtSoftwarePipelineDepth/StoreStage`, KernelConfig.h 28-29), one buffer, in the
  pipeliner's order (SPIRV/Passes.cpp 485-561);
- known register layouts, Tensile's WMMA solution 99 (strixhalo_Cijk_Ailk_Bljk_HHS_BH.yaml):
  PrefetchGlobalRead 1 with 1LDSBuffer, one buffer, ScheduleIterAlg 3.
"""
pipeline_defaults(::AffineMatrixOperands) = (1, 0, :pipeliner)
pipeline_defaults(::ScalarOperands) = (1, 1, :pipeliner)
pipeline_defaults(::MappedOperands) = (1, 1, :tensile)

"""IREE's shared memory use of a pipeline: `getMultiBufferMemoryUsage` (KernelConfig.cpp
492-498) of one buffer's `bytes`."""
multibuffer_bytes(bytes, depth, store_stage) = depth == 0 ? bytes : bytes * (store_stage == 1 ? depth : depth + 1)

"""
    pipeline_rule(contract, tile, layouts, facts, K; stages = pipeline_defaults(contract)) -> (PipelinePlan, padded)

The K loop of a tile and whether its shared tiles are padded. Depth, store stage and order
start from `stages` and fit the shared budget:
- a guarded tile copies each tile before it multiplies it (depth 0): its edge copies lower
  only that way (Tensile's tail loop runs after the unrolled loop);
- no pipelining where the K loop folds away: a cooperative-matrix tile one atom deep
  (KernelConfig.cpp 1033-1039), a SIMT tile spanning K one buffer (577-584);
- the depth decreases until the padded buffers (`getTileBytes`, which counts the padding,
  482-490), and an inexact tile's epilogue scratch, fit `sharedbudget` (KernelConfig.cpp
  1044-1055, 594-612);
- the tiles are padded where the padded buffers then fit, else not (GPUReduceBankConflicts
  skips its padding when it would overflow the shared memory, GPUReduceBankConflicts.cpp
  170-186).
Operand slots by [`operand_slots`](@ref); schedules without one-tile register prefetch give
each phase its slot.
"""
function pipeline_rule(contract, tile, layouts, facts, K; stages=pipeline_defaults(contract))
    depth, store, order = stages
    ka = params(tile).KA
    if !isexact(tile)
        depth = 0
    elseif contract isa ScalarOperands
        K == bk(tile) && ((depth, store) = (1, 1))
    elseif ka <= 1
        depth = 0
    end
    bytes = known_or_rule_bytes(contract, tile, layouts, true)
    scratch = epilogue_scratch(contract, tile)
    while depth > 0 && multibuffer_bytes(bytes, depth, store) + scratch > facts.sharedbudget
        depth -= 1
    end
    padded = multibuffer_bytes(bytes, depth, store) + scratch <= facts.sharedbudget
    # PrefetchGlobalRead=2 (depth 2 through two buffers) and depth 0 give each phase its slot.
    prefetching = depth >= 1 && !(depth == 2 && store == 1)
    pipeline = PipelinePlan(; depth, store_stage=store, phases=ka,
                            operand_slots=prefetching ? operand_slots(contract, ka, facts) : ka, order)
    pipeline, padded
end

"""
    operand_slots(contract, phases, facts) -> Int

The register slots a prefetching K tile's `phases` keep operand fragments in:
- opaque fragments: each phase's fragments load right before its products, one slot.
  IREE's unrolling (SPIRVTileAndVectorizeToCooperativeOps.cpp 271-279, 445-451) emits every
  fragment load of the K tile ahead of its products and leaves their order to the device
  compiler, which no scheduling barrier constrains; one slot is that program in load order,
  where all loads first kept 311 VGPRs live before scheduling and spilled 57 on RADV gfx1151
  for the 128x128 tile;
- known register layouts and register tiles, Tensile: solution 99's one slot behind its
  scheduling barrier where the facts have one, else PrefetchLocalRead=1, the next phase's
  fragments loaded during the current phase's products (min(PLR+1, LoopIters) buffers,
  Common.py 608-636; CUTLASS's two-stage mainloops likewise load k_block+1 while
  multiplying k_block).
"""
operand_slots(::AffineMatrixOperands, phases, facts) = 1
operand_slots(::Union{MappedOperands,ScalarOperands}, phases, facts) = facts.scheduling_barrier ? 1 : phases
known_or_rule_bytes(contract, tile, layouts, padded) = shared_tile_bytes(contract, tile, layouts, padded)
known_or_rule_bytes(::MappedOperands, tile, layouts, padded) = known_layout_bytes(tile)
# The layout algebra builds the known layouts once per tile.
@generated known_layout_bytes(::Type{T}) where {T} =
    (c = known_layout_copies(T); (storage_extent(c[1].destination) + storage_extent(c[2].destination)) * sizeof(stagingtype(T)))

# ── tile (IREE's MMA schedule; Tensile's solution parameters) ────────────────

"""IREE's MMA heuristic seeds (Common/GPU/GPUHeuristics.h 79-90): subgroups per workgroup,
M x N intrinsic tiles per subgroup, K intrinsic tiles per subgroup and K elements per
subgroup, the elements taking precedence where not zero (`getBestKTileSizes`,
GPUHeuristics.cpp 359-407)."""
struct MMASeeds
    subgroups::Int
    tiles::Int
    k_tiles::Int
    k_elements::Int
end
"""
    matrix_seeds(problem) -> MMASeeds

The seeds of an opaque matrix tile for a problem (M, N, K), IREE's SPIR-V
cooperative-matrix config (SPIRV/KernelConfig.cpp 970-971): 4 subgroups and
`numKTilesPerSubgroup` = 2 K tiles (KernelConfig.cpp 42), the values both vendor configs
pass (AMDConfig.cpp 28, NVIDIAConfig.cpp 22). Their M x N tiles per subgroup are per vendor
(8 and 4); these take IREE's target-independent ones by the problem's arithmetic intensity
class ([`gemm_size`](@ref); `kDefaultSeeds`, Dialect/GPU/TargetUtils/KnownTargets.cpp
1574-1582): 2 small, 8 medium, 16 large and very large.
"""
function matrix_seeds(problem)
    size = gemm_size(problem...)
    MMASeeds(4, size === :small ? 2 : size === :medium ? 8 : 16, 2, 0)
end
"""The seeds of a register tile: Tensile's SGEMM solution parameters, four waves of an 8x8
ThreadTile (2x2 atoms of 4x4) and DepthU 16 (512 bits of fp32, IREE's same K seed)."""
register_seeds() = MMASeeds(4, 4, 0, 512 ÷ 32)

"""An IREE MMA schedule (GPUHeuristics.h `GPUMMASchedule`) of one M, N and K dimension:
the intrinsic, subgroups along M and N, intrinsic tiles per subgroup along M and N, and
intrinsic tiles along K."""
struct MMASchedule
    intrinsic::NTuple{3,Int}
    m_subgroups::Int
    n_subgroups::Int
    m_tiles::Int
    n_tiles::Int
    k_tiles::Int
end
schedule_m(s::MMASchedule) = s.m_subgroups * s.m_tiles * s.intrinsic[1]
schedule_n(s::MMASchedule) = s.n_subgroups * s.n_tiles * s.intrinsic[2]
schedule_k(s::MMASchedule) = s.k_tiles * s.intrinsic[3]

"""IREE's arithmetic-intensity class of a GEMM (Dialect/GPU/TargetUtils/ConfigUtils.cpp
390-422) with the default cutoffs of a target that reports no peak rates (184-206): small
at or below 1, large from 1000, very large from 7000."""
function gemm_size(M, N, K)
    intensity = div(2 * Int128(M) * N * K, Int128(M) * N + Int128(N) * K + Int128(M) * K)
    intensity <= 1 ? :small : intensity >= 7000 ? :verylarge : intensity >= 1000 ? :large : :medium
end

"""IREE's intrinsic order (GPUHeuristics.cpp 724-831), `true` if intrinsic `a` (M, N, K)
comes before `b` for the problem (M, N, K)."""
function intrinsic_before(problem, a, b)
    M, N, K = problem
    util(i) = min(M, i[1]) / i[1] * (min(N, i[2]) / i[2])
    ua, ub = util(a), util(b)
    both = M < max(a[1], b[1]) && N < max(a[2], b[2])
    both && max(ua, ub) >= 2 * min(ua, ub) && return ua > ub
    ka, kb = K % a[3] == 0, K % b[3] == 0
    ka != kb && return ka
    ma, mb = M % a[1] == 0 && N % a[2] == 0, M % b[1] == 0 && N % b[2] == 0
    ma != mb && return ma
    compute(i) = i[1] * i[2] * i[3]; area(i) = (i[1] + i[2]) * i[3]
    if both && ua == ub
        a[1] * a[2] != b[1] * b[2] && return a[1] * a[2] < b[1] * b[2]
        ua >= 0.10 && compute(a) != compute(b) && return compute(a) < compute(b)
    end
    if gemm_size(M, N, K) === :verylarge
        compute(a) != compute(b) && return compute(a) > compute(b)
        area(a) != area(b) && return area(a) < area(b)
        return a[3] < b[3]
    end
    area(a) != area(b) && return area(a) > area(b)
    a[3] > b[3]
end

"""IREE's `canTargetIntrinsic` (GPUHeuristics.cpp 289-357) for one M, N and K: aligned
dimensions where alignment is required, else no very skinny operand (at most 4 rows or
columns against more than a subgroup of the other)."""
function can_target(problem, intrinsic, subgroup, aligned::Bool)
    M, N, K = problem
    aligned && return M % intrinsic[1] == 0 && N % intrinsic[2] == 0 && K % intrinsic[3] == 0
    !((M <= 4 && N > subgroup) || (N <= 4 && M > subgroup))
end

"""IREE's `adjustSeedsForTarget` baseline (GPUHeuristics.cpp 871-906): with a known core
count, halve the tiles per subgroup until the estimated workgroups fill every core,
except for small GEMMs."""
function adjust_seeds(seeds::MMASeeds, problem, intrinsic, cores)
    cores > 0 && gemm_size(problem...) !== :small || return seeds
    M, N, _ = problem
    tiles = seeds.tiles
    workgroups(t) = div(Int128(M) * N, t * intrinsic[1] * intrinsic[2] * seeds.subgroups)
    while workgroups(tiles) < cores && tiles > 1
        tiles ÷= 2
    end
    MMASeeds(seeds.subgroups, tiles, seeds.k_tiles, seeds.k_elements)
end

# IREE's `distributeTilesUsingGCD` (GPUHeuristics.cpp 412-421): (distributed, total left, budget left).
distribute_gcd(total, budget) = (g = gcd(total, budget); (g, total ÷ g, budget ÷ g))

"""IREE's `getOptimalMMASchedule` (GPUHeuristics.cpp 487-696) for one M, N and K dimension:
the subgroups and tiles of the seeds split between M and N, the square-root split to a
dimension the split divides evenly, the rest by greatest common divisors; for imbalanced
problems the remaining tiles go to the dominant dimension. K tiles from `getBestKTileSizes`
(359-407)."""
function optimal_schedule(problem, intrinsic, seeds::MMASeeds)
    M, N, K = problem
    mtotal0, ntotal0 = cld(M, intrinsic[1]), cld(N, intrinsic[2])
    mtotal, ntotal = mtotal0, ntotal0
    subgroups, tiles = seeds.subgroups, seeds.tiles
    sg_sqrt = 1 << cld(floor(Int, log2(subgroups)), 2)
    tile_sqrt = 1 << (floor(Int, log2(tiles)) ÷ 2)
    split = sg_sqrt * tile_sqrt
    ms = ns = mt = nt = 1
    if mtotal > split && mtotal % split == 0
        ms, mt = sg_sqrt, tile_sqrt; mtotal ÷= split; subgroups ÷= sg_sqrt; tiles ÷= tile_sqrt
        ns, ntotal, subgroups = distribute_gcd(ntotal, subgroups)
        nt, ntotal, tiles = distribute_gcd(ntotal, tiles)
    elseif ntotal > split && ntotal % split == 0
        ns, nt = sg_sqrt, tile_sqrt; ntotal ÷= split; subgroups ÷= sg_sqrt; tiles ÷= tile_sqrt
        ms, mtotal, subgroups = distribute_gcd(mtotal, subgroups)
        mt, mtotal, tiles = distribute_gcd(mtotal, tiles)
    else
        ns, ntotal, subgroups = distribute_gcd(ntotal, subgroups)
        nt, ntotal, tiles = distribute_gcd(ntotal, tiles)
        ms, mtotal, subgroups = distribute_gcd(mtotal, subgroups)
        mt, mtotal, tiles = distribute_gcd(mtotal, tiles)
    end
    # Heavily imbalanced problems (4:1 tiles, both at least 8) take the remaining tiles
    # along the dominant dimension (GPUHeuristics.cpp 621-644).
    least = min(mtotal0, ntotal0)
    if least >= 8 && tiles > 1
        if mtotal0 >= 4ntotal0
            t = min(tiles, mtotal); t > mt && (tiles ÷= t ÷ mt; mt = t)
        elseif ntotal0 >= 4mtotal0
            t = min(tiles, ntotal); t > nt && (tiles ÷= t ÷ nt; nt = t)
        end
    end
    ktotal = cld(K, intrinsic[3])
    best = seeds.k_elements > 0 ? cld(seeds.k_elements, intrinsic[3]) : seeds.k_tiles
    MMASchedule(intrinsic, ms, ns, mt, nt, gcd(ktotal, best))
end

"""Apply the same tile distribution with the output axes interchanged.
Map its factors back to the original MMA axes before checking the copies."""
function transposed_schedule(problem, intrinsic, seeds)
    m, n, k = problem
    im, in_, ik = intrinsic
    s = optimal_schedule((n, m, k), (in_, im, ik), seeds)
    return MMASchedule(intrinsic, s.n_subgroups, s.m_subgroups, s.n_tiles, s.m_tiles, s.k_tiles)
end

"""IREE's `fitScheduleInSharedMemory` (GPUHeuristics.cpp 239-287): until `valid`, take one
tile from M, else N, else K, then one subgroup from M, else N. With `shrink_n=false`,
keep the number of N tiles while fitting the other dimensions. Keep at least
`min_k_tiles` reduction tiles. Return `nothing` if none fit."""
function fit_schedule(s::MMASchedule, valid; shrink_n::Bool=true, min_k_tiles::Int=1)
    while !valid(s)
        if s.m_tiles > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles - 1, s.n_tiles, s.k_tiles)
        elseif shrink_n && s.n_tiles > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles - 1, s.k_tiles)
        elseif s.k_tiles > min_k_tiles
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, s.k_tiles - 1)
        elseif s.m_subgroups > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups - 1, s.n_subgroups, s.m_tiles, s.n_tiles, s.k_tiles)
        elseif s.n_subgroups > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups - 1, s.m_tiles, s.n_tiles, s.k_tiles)
        else
            return nothing
        end
    end
    s
end

"""IREE's padded bounds of an unaligned problem (Dialect/GPU/TargetUtils/ConfigUtils.cpp
836-870): a dimension past 128 rounds up to a multiple of 128, one past 32 to a multiple of
32, so a guarded tile is derived as for the aligned problem it pads to."""
padded_problem(problem) = map(d -> d > 128 ? cld(d, 128) * 128 : d > 32 ? cld(d, 32) * 32 : d, problem)

"""The tile of a schedule: atom `AT` of `L` lanes, exact where `exact` says."""
schedule_tile(s::MMASchedule, ::Type{AT}, L, exact::Bool) where {AT} =
    GemmTile{AT,s.m_tiles,s.n_tiles,s.m_subgroups,s.n_subgroups,s.k_tiles,L,exact,Int32}

"""Whether a schedule is valid on these facts:
- IREE's `isValidMMASchedule` (GPUHeuristics.cpp 204-233): aligned to the problem where
  `aligned`; each operand's extent along its contiguous dimension, in 128-bit vectors of
  the second input's type, a multiple or a divisor of the workgroup's threads;
- IREE's shared limit of `deduceMMASchedule` (1023-1042, `calculateOperandsSharedMemoryUsedInBytes`
  73-106): the operand tiles, unpadded, and a guarded matrix tile's epilogue scratch within
  `sharedbudget` (the padding is decided with the pipeline, [`pipeline_rule`](@ref));
- this generator's lowering: each operand's 16-byte copies or storage vectors spread evenly
  over the workgroup's threads, the workgroup within the device's limit.
`T` is the staging type, `scratch` the scratch bytes per subgroup. `distributed = false`
leaves out IREE's vector condition, a precondition of its VectorDistribute transfer reads,
for tiles IREE does not distribute that way (guarded attention tiles)."""
function valid_schedule(s::MMASchedule, problem, L, contract, layouts, inputs, ::Type{T}, scratch, facts, aligned::Bool;
                        distributed::Bool=true) where {T}
    M, N, K = problem
    aligned && !(M % schedule_m(s) == 0 && N % schedule_n(s) == 0 && K % schedule_k(s) == 0) && return false
    WG = s.m_subgroups * s.n_subgroups * L; BK = schedule_k(s); sw = 16 ÷ sizeof(T)
    WG <= facts.workgrouplimit || return false
    rows = (schedule_m(s), schedule_n(s))
    elements = 16 ÷ sizeof(inputs[2])
    for (R, contiguous, Tg) in zip(rows, layouts, inputs)
        vectors = (contiguous === :r ? R : BK) ÷ elements
        distributed && !(vectors % WG == 0 || WG % vectors == 0) && return false
        minor = shared_minor(contract, contiguous)
        width = copy_width(R, BK, Tg, minor, WG, sw; order = contiguous)
        if width == 0 && !distributed
            width = copy_width(R, BK, Tg, minor, WG, sw; order = contiguous === :r ? :k : :r)
        end
        width > 0 || return false
    end
    sum(rows) * BK * sizeof(T) + s.m_subgroups * s.n_subgroups * scratch <= facts.sharedbudget
end

"""IREE's `deduceMMASchedule` (GPUHeuristics.cpp 959-1046) as the SPIR-V cooperative-matrix
config calls it (SPIRV/KernelConfig.cpp 987-989): the intrinsics in IREE's order, the first
that targets the problem, its optimal schedule for the seeds, without adjusting them to the
cores (no target is passed, so `adjustSeedsForTarget` returns at once, 876-881), fitted to
the device; `nothing` if none fits. `promote_c`: C passes through shared memory, a guarded
tile's epilogue scratch (LLVMGPU's `doCPromotion` for padding or an existing accumulator,
Dialect/GPU/TargetUtils/ConfigUtils.cpp 293-300)."""
function deduce_schedule(problem, intrinsics, seeds, L, contract, layouts, inputs, facts, aligned::Bool,
                         promote_c::Bool; transpose_schedule = false)
    for intrinsic in sort(intrinsics; lt=(a, b) -> intrinsic_before(problem, a, b))
        can_target(problem, intrinsic, L, aligned) || continue
        s = transpose_schedule ? transposed_schedule(problem, intrinsic, seeds) :
                                 optimal_schedule(problem, intrinsic, seeds)
        # A guarded matrix tile stages each subgroup's accumulator tile through fp32 scratch.
        scratch = promote_c ? intrinsic[1] * intrinsic[2] * sizeof(Float32) : 0
        fitted = fit_schedule(s, x -> valid_schedule(x, problem, L, contract, layouts, inputs, Float16, scratch, facts, aligned))
        fitted === nothing || return fitted
    end
    nothing
end

"""The fp16 x fp16 -> fp32 subgroup matrix shapes of the facts, as (M, N, K)."""
matrix_intrinsics(facts, ::Type{Ta}, ::Type{Tb}) where {Ta,Tb} =
    Ta === Tb === Float16 && facts.coopmatsubgroup > 0 ?
        unique([(s.M, s.N, s.K) for s in Shaders.matrix_shapes(facts)
                if s.ab === Float16 && s.acc === Float32 && s.scope isa Shaders.SubgroupScope]) : NTuple{3,Int}[]

"""The lanes of a register tile's subgroup: the device's subgroup width where it is one of
Tensile's wavefront sizes (32 or 64, Common.py 1081), else Tensile's default 64 (1716); the
lanes form an `LM x LN` grid, `LM >= LN`."""
register_lanes(facts) = facts.subgroup in (32, 64) ? facts.subgroup : 64
function register_atom(L)
    lm = 1 << cld(trailing_zeros(L), 2)
    OuterProduct{4,4,lm,L ÷ lm}
end

"""
    traversal_rule(contract, tile, pipeline) -> TraversalPlan

The order workgroups take output tiles in (groups of `group` column tiles sharing a row
tile, Tensile's WorkGroupMapping, [`grid_tile`](@ref)) and the K rotation of their loops:
- opaque matrix fragments, IREE: workgroups are distributed over the tiles by
  `TileAndDistributeToWorkgroupsUsingForall` (SPIRV/Passes.cpp 117-128) with the output's
  innermost dimension on workgroup x and no reordering pass on the cooperative-matrix
  pipeline; C's contiguous dimension is M here, so consecutive workgroups walk M: group 1;
- register tiles, Tensile's default WorkGroupMapping 8 (Common.py 1713), no stagger;
- known register layouts, Tensile's solution: one buffer is solution 99 (WorkGroupMapping
  8, StaggerU 32, StaggerUStride 256), two buffers solution 71 (WorkGroupMapping 1, no
  stagger; strixhalo_Cijk_Ailk_Bljk_HHS_BH.yaml). A guarded tile's K loop ends in its
  residue block, which a rotation would move ([`validate_traversal`](@ref)): no stagger.
"""
traversal_rule(::AffineMatrixOperands, tile, pipeline) = TraversalPlan(group=1)
traversal_rule(::ScalarOperands, tile, pipeline) = TraversalPlan(group=8)
traversal_rule(::MappedOperands, tile, pipeline) =
    shared_buffers(pipeline) == 2 ? TraversalPlan(group=1) :
    isexact(tile) ? TraversalPlan(group=8, stagger=32, stagger_stride=256) : TraversalPlan(group=8)

# ── derivation ────────────────────────────────────────────────────────────────

"""A plan specification: what [`derived_plan`](@ref) builds."""
struct PlanSpec
    tile::DataType
    contract::OperandContract
    layouts::NTuple{2,Symbol}
    pipeline::PipelinePlan
    traversal::TraversalPlan
    padded::Bool
end
"""Whether a specification's workgroup, shared buffers and epilogue scratch fit the device:
the check a tile derived for one atom does not make for another one (a flexible atom's
guarded epilogue stages its whole accumulator through scratch)."""
function fits(spec::PlanSpec, facts)
    q = pipeline_params(spec.pipeline)
    bytes = multibuffer_bytes(known_or_rule_bytes(spec.contract, spec.tile, spec.layouts, spec.padded), q.depth, q.store_stage)
    wgsize(spec.tile) <= facts.workgrouplimit && bytes + epilogue_scratch(spec.contract, spec.tile) <= facts.sharedbudget
end
# A mapped epilogue stores each fragment through its map, without scratch.
epilogue_scratch(contract, tile) = scratch_bytes(tile)
epilogue_scratch(::MappedOperands, tile) = 0
epilogue_scratch(::SharedMatrixOperands, tile) = bm(tile) * bn(tile) * sizeof(Float32)
build(spec::PlanSpec, op::GemmOperation) = derived_plan(spec.tile, spec.contract, Val(spec.layouts), op.Ta, op.Tb,
                                                       spec.pipeline, spec.traversal, Val(spec.padded))

"Use a different A operand source with the same copy ownership, shared tile and MMA."
@generated function with_a_source(::Val{P}, ::Val{S}) where {P,S}
    a = P.copy_a
    GemmPlan(plan_tile(P), CopyPlan(a.map, S, a.destination, copy_load(a), copy_store(a)), P.copy_b;
             matrix = P.matrix, pipeline = P.pipeline, traversal = P.traversal, storage_elements = plan_placement(P))
end

"""
    exactness(tile, contract, op, facts) -> GemmTile

The tile exact where it divides the operation, unless an opaque fragment's direct store
cannot write C: unsplit, with C needing edge stores (β, unaligned columns), a strided
matrix tile stores through its guarded epilogue.
"""
function exactness(tile, contract, op::GemmOperation, facts, buffers)
    divides = op.M % bm(tile) == 0 && op.N % bn(tile) == 0 && op.K % bk(tile) == 0
    direct = !(contract isa StridedOperands && op.guarded_output &&
               splitsfor(tile, buffers, facts, op.M, op.N, op.K) == 1)
    divides && direct ? tile : guardedtile(tile)
end

"""The specification of a tile: its exactness, pipeline, padding and traversal by the rules."""
function tile_spec(tile, contract, op::GemmOperation, facts; stages=pipeline_defaults(contract), layouts=op.layouts)
    pipeline, padded = pipeline_rule(contract, tile, layouts, facts, op.K; stages)
    t = exactness(tile, contract, op, facts, shared_buffers(pipeline))
    t === tile || ((pipeline, padded) = pipeline_rule(contract, t, layouts, facts, op.K; stages))
    PlanSpec(t, contract, layouts, pipeline, traversal_rule(contract, t, pipeline), padded)
end

"""The opaque matrix tile IREE's cooperative-matrix config derives (SPIRV/KernelConfig.cpp
902-1065), aligned where it can be, else guarded; `nothing` without matrix atoms. The seeds
are those of each bounds' size class ([`matrix_seeds`](@ref)) unless `seeds` names them."""
function strided_tile(op::GemmOperation, facts; seeds=nothing, seeding=matrix_seeds,
                      padded_only::Bool=false, contract=StridedOperands(), transpose_schedule=false)
    intrinsics = matrix_intrinsics(facts, op.Ta, op.Tb)
    isempty(intrinsics) && return nothing
    problem = (op.M, op.N, op.K); L = facts.coopmatsubgroup
    padded = (padded_problem(problem), true)
    bounds_to_try = padded_only ? (padded,) : ((problem, true), padded, (problem, false))
    for (bounds, aligned) in bounds_to_try
        promote_c = contract isa SharedMatrixOperands || padded_only || !aligned || op.guarded_output
        s = deduce_schedule(bounds, intrinsics, something(seeds, seeding(bounds)), L, contract, op.layouts,
                            (op.Ta, op.Tb), facts, aligned, promote_c; transpose_schedule)
        s === nothing || return schedule_tile(s, Cooperative{s.intrinsic...}, L, true)
    end
    nothing
end

staged_matrix_seeds(bounds) = let s = matrix_seeds(bounds)
    MMASeeds(1, s.tiles, s.k_tiles, s.k_elements)
end

"""Derive opaque matrix plans with a staged epilogue. Tuning considers both
output-axis orders and more subgroups for exact tiles when the device verifies them."""
function staged_matrix_specs(op::GemmOperation, facts; alternatives::Bool = false)
    specs = plan_specs(op, facts; alternatives, seeding = staged_matrix_seeds,
                      matrix_contract = SharedMatrixOperands(), matrix_only = true)
    if alternatives
        mirrored = plan_specs(op, facts; alternatives, seeding = staged_matrix_seeds,
                              matrix_contract = SharedMatrixOperands(), matrix_only = true,
                              transpose_schedule = true)
        append!(specs, filter(spec -> !(spec in specs), mirrored))
        subgroup_limit = min(matrix_seeds((op.M, op.N, op.K)).subgroups,
                             facts.workgrouplimit ÷ facts.coopmatsubgroup)
        for subgroups in (2, 4)
            subgroups <= subgroup_limit || continue
            seeding = bounds -> begin
                s = matrix_seeds(bounds)
                MMASeeds(subgroups, s.tiles, s.k_tiles, s.k_elements)
            end
            for transpose_schedule in (false, true)
                multi = plan_specs(op, facts; alternatives, seeding,
                                   matrix_contract = SharedMatrixOperands(), matrix_only = true,
                                   transpose_schedule)
                append!(specs, filter(spec -> isexact(spec.tile) && wgsize(spec.tile) > facts.coopmatsubgroup &&
                                              !(spec in specs), multi))
            end
        end
        # A depth-zero schedule uses the same lowering as the mandatory
        # single-buffer path for guarded transfers.
        for spec in copy(specs)
            unbuffered = tile_spec(spec.tile, spec.contract, op, facts;
                                   stages = (0, 1, :pipeliner), layouts = spec.layouts)
            unbuffered = with_group(unbuffered, traversal_params(spec.traversal).group)
            fits(unbuffered, facts) && !(unbuffered in specs) && push!(specs, unbuffered)
        end
    end
    return specs
end

"""The register tile of an operation: Tensile's SGEMM parameters as MMA seeds over the
outer-product atom of the device's subgroup ([`register_atom`](@ref)), fitted by IREE's
rules like a matrix tile. A guarded tile keeps Tensile's DepthU: Tensile runs the K
remainder in its tail loop, where IREE's greatest common divisor with an unaligned K
(`getBestKTileSizes`, 4 for K = 300) leaves the copies of a skinny operand (N = 1) fewer
16-byte vectors than threads."""
function register_tile(op::GemmOperation, facts)
    tile = fit_register_tile(op, facts)
    tile === nothing &&
        throw(ArgumentError("no register tile fits a $(op.M)x$(op.N)x$(op.K) product with layouts $(op.layouts) on this device"))
    return tile
end

function fit_register_tile(op::GemmOperation, facts; min_k::Int=1, accepts=Returns(true))
    L = register_lanes(facts); AT = register_atom(L); contract = ScalarOperands()
    intrinsic = (atom_m(AT), atom_n(AT), 1)
    problem = (op.M, op.N, op.K)
    base = register_seeds()
    # A narrow operand may have too few copy vectors for the original workgroup.
    # Refit with fewer subgroups so that the K seed is available again. Shrinking
    # K further within the original fit can only reduce the number of copies.
    widths = (base.subgroups, base.subgroups ÷ 2, 1)
    for subgroups in widths, (bounds, aligned) in ((problem, true), (padded_problem(problem), true), (problem, false))
        seeds = adjust_seeds(MMASeeds(subgroups, base.tiles, base.k_tiles, max(base.k_elements, min_k)),
                             bounds, intrinsic, facts.cores)
        s = optimal_schedule(bounds, intrinsic, seeds)
        aligned || (s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, seeds.k_elements))
        valid = x -> valid_schedule(x, bounds, L, contract, op.layouts, (op.Ta, op.Tb), Float32, 0, facts, aligned) &&
                     accepts(schedule_tile(x, AT, L, true))
        fitted = fit_schedule(s, valid; min_k_tiles=min_k)
        fitted === nothing || return schedule_tile(fitted, AT, L, true)
    end
    return nothing
end

"""Tensile's WMMA solution 99 as a tile (MT 128x128, DepthU 32, four wave32 subgroups),
where the facts know the register layout and the operation is Tensile's NN problem
(A m-contiguous, B k-contiguous, half inputs); `nothing` elsewhere."""
function known_layout_tile(op::GemmOperation, facts)
    facts.mapped_matrix && op.layouts == (:r, :k) && (16, 16, 16) in matrix_intrinsics(facts, op.Ta, op.Tb) &&
        facts.coopmatsubgroup == 32 || return nothing
    GemmTile{Coop,4,4,2,2,2,32,true,Int32}
end

"""The flexible-dimension alternative of a matrix tile (VK_NV_cooperative_matrix2 ranges):
one instruction covering each subgroup's whole tile, where a range of the facts holds it."""
function flexible_tile(tile, facts)
    p = params(tile)
    m, n = p.STM * atom_m(p.AT), p.STN * atom_n(p.AT)
    (p.STM, p.STN) == (1, 1) && return nothing
    shape = Shaders.MatrixShape(Float16, Float32, m, n, atom_k(p.AT), Shaders.SubgroupScope())
    any(r -> Shaders.supports(r, shape), facts.coopmat ? facts.shape_ranges : Shaders.MatrixShapeRange[]) || return nothing
    GemmTile{Cooperative{m,n,atom_k(p.AT)},1,1,p.WM,p.WN,p.KA,p.L,p.EXACT,p.I}
end

"""The specification with the other store stage (IREE's two schedules,
`loadStoreStage0` and `loadGlobalStage0`, Common/GPU/GPUPipelining.cpp 638-642)."""
function other_stage(spec::PlanSpec, op, facts)
    q = pipeline_params(spec.pipeline)
    q.depth >= 1 || return nothing
    tile_spec(spec.tile, spec.contract, op, facts; stages=(q.depth, 1 - q.store_stage, pipeline_order(spec.pipeline)),
              layouts=spec.layouts)
end

"""
    derive(operation, facts) -> Vector{GemmPlan}

The plans of `operation` (a [`GemmOperation`](@ref)) on a device with `facts`
(`Mantle.caps(dev)`), each valid by construction, the first the default:
- half inputs on a device with matrix atoms: where the facts know the register layout and
  the problem is Tensile's, Tensile's WMMA solution ([`known_layout_tile`](@ref)); the
  opaque tile of IREE's cooperative-matrix config ([`strided_tile`](@ref));
- otherwise the register tile of Tensile's SGEMM parameters ([`register_tile`](@ref)).
The others are the tuning space [`tune`](@ref) measures, spanned as Tensile's tuning spans
its solution parameters (Common.py 1059-1068, `WorkGroupMapping` "should be tuned together"
with StaggerU, 1008-1010):
- the opaque tile for each of IREE's size-class seeds and their halvings (16, 8, 4, 2 and 1
  M x N tiles per subgroup, [`matrix_seeds`](@ref)), and the flexible-dimension atom
  covering the default's subgroup tiles ([`flexible_tile`](@ref));
- each with the other store stage ([`other_stage`](@ref)): one buffer and two;
- each opaque tile that prefetches also in Tensile's operation order, next to the MLIR
  pipeliner's ([`with_order`](@ref));
- each in the workgroup orders 1, 2, 4 and 8 (Tensile's WorkGroupMapping, its K stagger
  kept).
"""
function derive(op::GemmOperation, facts)
    [build(spec, op) for spec in plan_specs(op, facts)]
end
"""The specifications [`derive`](@ref) builds, in its order; with `alternatives = false`
only the first, the default."""
function plan_specs(op::GemmOperation, facts; alternatives::Bool=true, seeding=matrix_seeds,
                    include_padded::Bool=false, matrix_contract=StridedOperands(), matrix_only::Bool=false,
                    transpose_schedule::Bool=false)
    specs = PlanSpec[]
    add(spec) = spec === nothing || spec in specs || !fits(spec, facts) || push!(specs, spec)
    known = known_layout_tile(op, facts)
    known === nothing || add(tile_spec(known, MappedOperands(), op, facts))
    alternatives || isempty(specs) || return specs
    strided = strided_tile(op, facts; seeding, contract=matrix_contract, transpose_schedule)
    if strided !== nothing
        add(tile_spec(strided, matrix_contract, op, facts))
        alternatives || return specs
        # IREE's size-class seeds (2, 8 and 16 tiles per subgroup) and their halvings.
        seeds = seeding((op.M, op.N, op.K))
        for padded_only in (include_padded ? (false, true) : (false,)), tiles in (16, 8, 4, 2, 1)
            tile = strided_tile(op, facts;
                seeds=MMASeeds(seeds.subgroups, tiles, seeds.k_tiles, seeds.k_elements), padded_only,
                contract=matrix_contract, transpose_schedule)
            tile === nothing || add(tile_spec(tile, matrix_contract, op, facts))
        end
        flexible = flexible_tile(strided, facts)
        flexible === nothing || add(tile_spec(flexible, matrix_contract, op, facts))
    else
        matrix_only && return specs
        add(tile_spec(register_tile(op, facts), ScalarOperands(), op, facts))
        alternatives || return specs
    end
    foreach(spec -> add(other_stage(spec, op, facts)), copy(specs))
    foreach(spec -> add(with_order(spec, :tensile)), copy(specs))
    foreach(spec -> foreach(group -> add(with_group(spec, group)), (1, 2, 4, 8)), copy(specs))
    specs
end

"""The specification of an opaque matrix tile that prefetches (depth 1 or more) with its
operations in `order`, else `nothing`: `:tensile` is Tensile's ScheduleIterAlg (Common.py
729-732; KernelWriter.py `makeSubIterSchedule` from 922: iteration code interleaving the
next tile's global reads and local writes with the MACs, algorithm 1 for two LDS buffers
from 949, algorithm 3 for one from 1103), as known-layout plans run it
([`reference_pipeline_schedule`](@ref)). Depth 0 has one order."""
function with_order(spec::PlanSpec, order)
    spec.contract isa AffineMatrixOperands && pipeline_params(spec.pipeline).depth >= 1 || return nothing
    q = pipeline_params(spec.pipeline)
    PlanSpec(spec.tile, spec.contract, spec.layouts, PipelinePlan(; q..., order), spec.traversal, spec.padded)
end

"""The specification with workgroup order `group` (Tensile's WorkGroupMapping), its K
stagger kept."""
function with_group(spec::PlanSpec, group)
    t = traversal_params(spec.traversal)
    PlanSpec(spec.tile, spec.contract, spec.layouts, spec.pipeline,
             TraversalPlan(; group, stagger=t.stagger, stagger_stride=t.stagger_stride), spec.padded)
end
