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
    shared_tile(contract, extent, depth, contiguous, T) -> Layout

The shared tile, in elements of its (row, K) coordinates, of an operand with `extent` rows
(M or N) and `depth` K, selected from the copy atoms on both of its sides as CuTe selects a
shared layout atom for the operand's consumer (`ss_smem_selector`, builders/sm90_common.inl):

- shared to operand, by the operand atom's contract: [`StridedOperands`](@ref) load one row-
  or column-major block with one stride (no swizzle: an opaque load has no per-element
  address). Their minor dimension is K, the dimension every matrix instruction's operand
  registers run along (a lane holds consecutive K of one row of A or one column of B: WMMA,
  `mma.sync`, XMX), so a fragment's registers fill from consecutive shared elements; with
  the rows' minor dimension RADV gathered each A fragment from 16 single 16-bit reads on
  gfx1151 (`ds_load_u16_d16`, 128 per 128x128x32 step). [`ScalarOperands`](@ref) read
  vectors along M and N, so their minor dimension is the rows' (CUTLASS SIMT's MN-major
  tiles). The other stride is the minor extent plus [`padding_elements`](@ref);
- global to shared: 16-byte vectors along the input's contiguous dimension `contiguous`
  (`:r` or `:k`) whatever the shared minor dimension: where they differ, each thread
  gathers vectors to store along the shared tile's minor dimension ([`operand_copy`](@ref)).
"""
shared_tile(::StridedOperands, extent, depth, contiguous, ::Type{T}) where {T} =
    Layout((extent, depth), (depth + padding_elements(T), 1))
shared_tile(::ScalarOperands, extent, depth, contiguous, ::Type{T}) where {T} =
    Layout((extent, depth), (1, extent + padding_elements(T)))
"""The shared tile's minor dimension for an input whose contiguous dimension is `contiguous`."""
shared_minor(::StridedOperands, contiguous) = :k
shared_minor(::ScalarOperands, contiguous) = :r

"""Elements the shared tile of [`shared_tile`](@ref) spans, its cosize: rows of the minor
extent, padded between them."""
function shared_tile_elements(contract, extent, depth, contiguous, ::Type{T}) where {T}
    pad = padding_elements(T)
    shared_minor(contract, contiguous) === :r ? depth * (extent + pad) - pad : extent * (depth + pad) - pad
end
"""Shared bytes one buffer of a tile's operands takes, by the layout rule."""
shared_tile_bytes(contract, tile, layouts) = (T = stagingtype(tile);
    (shared_tile_elements(contract, bm(tile), bk(tile), layouts[1], T) +
     shared_tile_elements(contract, bn(tile), bk(tile), layouts[2], T)) * sizeof(T))

"""
    copy_plan(tile, contract, layouts, inputs) -> (copy_a, copy_b)

The copies of a strided or register-tile plan: each operand's shared tile by
[`shared_tile`](@ref), its copy walking the input's contiguous dimension first in 16-byte
vectors ([`operand_copy`](@ref)), the repetitions addressed by Tensile's rule
([`global_read_offsets`](@ref)).
"""
function copy_plan(tile, contract, layouts, inputs)
    T = stagingtype(tile)
    da = shared_tile(contract, bm(tile), bk(tile), layouts[1], T)
    db = shared_tile(contract, bn(tile), bk(tile), layouts[2], T)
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
    build_plan(tile, contract, layouts, inputs, pipeline, traversal) -> GemmPlan

The plan of a derived tile: its copies and shared layouts by the contract's layout rule,
its tiled MMA, pipeline and traversal. Mapped operands take Tensile's known layouts and
place two buffers at Tensile's pointer-swap offsets.
"""
function build_plan(tile, contract::Union{StridedOperands,ScalarOperands}, layouts, inputs, pipeline, traversal)
    a, b = copy_plan(tile, contract, layouts, inputs)
    p = params(tile)
    mma = TiledMMA(MatrixAtom(p.AT; contract); subgroups=(p.WM,p.WN), atoms=(p.STM,p.STN,p.KA))
    GemmPlan(tile, a, b; matrix=mma, pipeline, traversal)
end
function build_plan(tile, ::MappedOperands, layouts, inputs, pipeline, traversal)
    a, b = known_layout_copies(tile)
    extents = (storage_extent(a.destination), storage_extent(b.destination))
    buffers = shared_buffers(pipeline)
    buffers in (1, 2) || throw(UnsupportedPlan("known-layout plans place one or two shared buffers"))
    GemmPlan(tile, a, b; matrix=known_layout_mma(tile), pipeline, traversal,
             storage_elements=buffers == 1 ? extents : pointer_swap_arena(extents))
end
# The layout algebra derives a plan once per specification, when this method specializes;
# calls return it as a constant.
@generated derived_plan(::Type{T}, ::C, ::Val{L}, ::Type{Ta}, ::Type{Tb}, ::P, ::R) where {T,C,L,Ta,Tb,P,R} =
    build_plan(T, C.instance, L, (Ta, Tb), P.instance, R.instance)

# ── schedule (pipeline depth, store stage, operand slots) ─────────────────────

"""The software pipelining a tile starts from, as (depth, store stage). Matrix tiles take the
pipeline of the Tensile solution their seeds are ([`matrix_seeds`](@ref): solution 99, MT
128x128, DepthU 32): PrefetchGlobalRead=1 with 1LDSBuffer, the next tile in registers and
one shared buffer, (1, 1), whatever the operand contract. Register tiles take IREE's SIMT
default, the same (1, 1) (SPIRV/KernelConfig.h 28-29). IREE's cooperative-matrix default,
two buffers (1, 0) (KernelConfig.h 31-32), is the other store stage every derivation also
yields ([`other_stage`](@ref)): with one operand slot it ran the 128x128 tile 67-92% of
rocBLAS on RADV gfx1151 where one buffer ran 77-100%, and within 3% of it on NVIDIA through
Vulkan."""
pipeline_defaults(::OperandContract) = (1, 1)

"""IREE's shared memory use of a pipeline: `getMultiBufferMemoryUsage` (KernelConfig.cpp
492-498) of one buffer's `bytes`."""
multibuffer_bytes(bytes, depth, store_stage) = depth == 0 ? bytes : bytes * (store_stage == 1 ? depth : depth + 1)

"""
    pipeline_rule(contract, tile, layouts, facts, K; stages = pipeline_defaults(contract)) -> PipelinePlan

The K loop of a tile. Depth and store stage start from `stages` and fit the shared budget:
- a guarded tile copies each tile before it multiplies it (depth 0): its edge copies lower
  only that way (Tensile's tail loop runs after the unrolled loop);
- no pipelining where the K loop folds away: a cooperative-matrix tile one atom deep
  (KernelConfig.cpp 1033-1039), a SIMT tile spanning K one buffer (577-584);
- the depth decreases until the buffers, and an inexact tile's epilogue scratch, fit
  `sharedbudget` (KernelConfig.cpp 1044-1055, 594-612).
Operand slots by [`operand_slots`](@ref); schedules without one-tile register prefetch give
each phase its slot.
"""
function pipeline_rule(contract, tile, layouts, facts, K; stages=pipeline_defaults(contract))
    depth, store = stages
    ka = params(tile).KA
    if !isexact(tile)
        depth = 0
    elseif contract isa ScalarOperands
        K == bk(tile) && ((depth, store) = (1, 1))
    elseif ka <= 1
        depth = 0
    end
    bytes = known_or_rule_bytes(contract, tile, layouts)
    scratch = scratch_bytes(tile)
    while depth > 0 && multibuffer_bytes(bytes, depth, store) + scratch > facts.sharedbudget
        depth -= 1
    end
    # PrefetchGlobalRead=2 (depth 2 through two buffers) and depth 0 give each phase its slot.
    prefetching = depth >= 1 && !(depth == 2 && store == 1)
    PipelinePlan(; depth, store_stage=store, phases=ka, operand_slots=prefetching ? operand_slots(contract, ka, facts) : ka)
end

"""
    operand_slots(contract, phases, facts) -> Int

The register slots a prefetching K tile's `phases` keep operand fragments in:
- opaque fragments, IREE's cooperative-matrix pipeline: each phase's fragments load right
  before its products, one slot, and the device compiler schedules them (IREE unrolls the K
  tile and places no local-read prefetch or scheduling barrier;
  SPIRVCooperativeMatrixVectorize, SPIRV/Passes.cpp 395-483). Two slots kept two phases of
  fragments live: 311 VGPRs before scheduling and 57 spilled on RADV gfx1151 for the 128x128
  tile, where one slot needs 249 and none spill;
- known register layouts and register tiles, Tensile: solution 99's one slot behind its
  scheduling barrier where the facts have one, else PrefetchLocalRead=1, the next phase's
  fragments loaded during the current phase's products (min(PLR+1, LoopIters) buffers,
  Common.py 608-636; CUTLASS's two-stage mainloops likewise load k_block+1 while
  multiplying k_block).
"""
operand_slots(::StridedOperands, phases, facts) = 1
operand_slots(::Union{MappedOperands,ScalarOperands}, phases, facts) = facts.scheduling_barrier ? 1 : phases
known_or_rule_bytes(contract, tile, layouts) = shared_tile_bytes(contract, tile, layouts)
known_or_rule_bytes(::MappedOperands, tile, layouts) = known_layout_bytes(tile)
# The layout algebra builds the known layouts once per tile.
@generated known_layout_bytes(::Type{T}) where {T} =
    (c = known_layout_copies(T); (storage_extent(c[1].destination) + storage_extent(c[2].destination)) * sizeof(stagingtype(T)))

# ── tile (IREE's MMA schedule; Tensile's solution parameters) ────────────────

"""IREE's MMA heuristic seeds (Common/GPU/GPUHeuristics.h 79-90): subgroups per workgroup,
M x N intrinsic tiles per subgroup, K elements per subgroup."""
struct MMASeeds
    subgroups::Int
    tiles::Int
    k_elements::Int
end
"""The seeds of a matrix atom: IREE's default seeds for large GEMMs ("Default seeds (CDNA
and other architectures)", Dialect/GPU/TargetUtils/KnownTargets.cpp 1576-1582: 4 subgroups,
16 tiles, `kCacheLineSizeBits / 2` = 512 bits of K), which are Tensile's WMMA solution 99:
four waves of 4x4 16x16 tiles, DepthU 32 halves."""
matrix_seeds(::Type{Ta}) where {Ta} = MMASeeds(4, 16, 512 ÷ (8 * sizeof(Ta)))
"""The seeds of a register tile: Tensile's SGEMM solution parameters, four waves of an 8x8
ThreadTile (2x2 atoms of 4x4) and DepthU 16 (512 bits of fp32, IREE's same K seed)."""
register_seeds() = MMASeeds(4, 4, 512 ÷ 32)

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
    MMASeeds(seeds.subgroups, tiles, seeds.k_elements)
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
    best = seeds.k_elements > 0 ? cld(seeds.k_elements, intrinsic[3]) : 1
    MMASchedule(intrinsic, ms, ns, mt, nt, gcd(ktotal, best))
end

"""IREE's `fitScheduleInSharedMemory` (GPUHeuristics.cpp 239-287): until `valid`, take one
tile from M, else N, else K, then one subgroup from M, else N; `nothing` if none is left."""
function fit_schedule(s::MMASchedule, valid)
    while !valid(s)
        if s.m_tiles > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles - 1, s.n_tiles, s.k_tiles)
        elseif s.n_tiles > 1
            s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles - 1, s.k_tiles)
        elseif s.k_tiles > 1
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

"""Whether a schedule is one MantleBLAS lowers on these facts (IREE's `isValidMMASchedule`,
GPUHeuristics.cpp 204-233, with this generator's distribution, and the shared limit of
`deduceMMASchedule`, 1023-1042): aligned to the problem where `aligned`, each operand's
copy ([`copy_shape`](@ref)) spread over the workgroup's threads, the workgroup within
the device's limit, the operands and a guarded matrix tile's epilogue scratch within
`sharedbudget`. `T` is the staging type, `scratch` the scratch bytes per subgroup."""
function valid_schedule(s::MMASchedule, problem, L, contract, layouts, inputs, ::Type{T}, scratch, facts, aligned::Bool) where {T}
    M, N, K = problem
    aligned && !(M % schedule_m(s) == 0 && N % schedule_n(s) == 0 && K % schedule_k(s) == 0) && return false
    WG = s.m_subgroups * s.n_subgroups * L; BK = schedule_k(s); sw = 16 ÷ sizeof(T)
    WG <= facts.workgrouplimit || return false
    rows = (schedule_m(s), schedule_n(s))
    for (R, contiguous, Tg) in zip(rows, layouts, inputs)
        first(copy_shape(R, BK, Tg, contiguous, shared_minor(contract, contiguous), WG, sw)) > 0 || return false
    end
    bytes = sum(map((R, contiguous) -> shared_tile_elements(contract, R, BK, contiguous, T), rows, layouts)) * sizeof(T)
    bytes + s.m_subgroups * s.n_subgroups * scratch <= facts.sharedbudget
end

"""IREE's `deduceMMASchedule` (GPUHeuristics.cpp 959-1046): the intrinsics in IREE's order,
the first that targets the problem, its seeds adjusted to the cores, its optimal schedule
fitted to the device; `nothing` if none fits."""
function deduce_schedule(problem, intrinsics, seeds, L, contract, layouts, inputs, facts, aligned::Bool)
    for intrinsic in sort(intrinsics; lt=(a, b) -> intrinsic_before(problem, a, b))
        can_target(problem, intrinsic, L, aligned) || continue
        s = optimal_schedule(problem, intrinsic, adjust_seeds(seeds, problem, intrinsic, facts.cores))
        # A guarded matrix tile stages each subgroup's accumulator tile through fp32 scratch.
        scratch = intrinsic[1] * intrinsic[2] * sizeof(Float32)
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

"""Tile order (groups of column tiles sharing a row tile in cache, Tensile's WorkGroupMapping):
2 for matrix tiles, the order the K32 WMMA solution runs fastest in on gfx1151 (tile orders
1 and 2 ran 3-7% ahead of the solution's 8 at 2048-4096); Tensile's default 8 (Common.py
1713) for register tiles."""
tile_order(::Type{<:Cooperative}) = 2
tile_order(::Type{<:OuterProduct}) = 8

# ── derivation ────────────────────────────────────────────────────────────────

"""A plan specification: what [`derived_plan`](@ref) builds."""
struct PlanSpec
    tile::DataType
    contract::OperandContract
    layouts::NTuple{2,Symbol}
    pipeline::PipelinePlan
    traversal::TraversalPlan
end
"""Whether a specification's workgroup, shared buffers and epilogue scratch fit the device:
the check a tile derived for one atom does not make for another one (a flexible atom's
guarded epilogue stages its whole accumulator through scratch)."""
function fits(spec::PlanSpec, facts)
    q = pipeline_params(spec.pipeline)
    bytes = multibuffer_bytes(known_or_rule_bytes(spec.contract, spec.tile, spec.layouts), q.depth, q.store_stage)
    wgsize(spec.tile) <= facts.workgrouplimit && bytes + epilogue_scratch(spec.contract, spec.tile) <= facts.sharedbudget
end
# A mapped epilogue stores each fragment through its map, without scratch.
epilogue_scratch(contract, tile) = scratch_bytes(tile)
epilogue_scratch(::MappedOperands, tile) = 0
build(spec::PlanSpec, op::GemmOperation) = derived_plan(spec.tile, spec.contract, Val(spec.layouts), op.Ta, op.Tb,
                                                       spec.pipeline, spec.traversal)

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

"""The specification of a tile: its exactness, pipeline and traversal by the rules."""
function tile_spec(tile, contract, op::GemmOperation, facts; stages=pipeline_defaults(contract), layouts=op.layouts)
    pipeline = pipeline_rule(contract, tile, layouts, facts, op.K; stages)
    t = exactness(tile, contract, op, facts, shared_buffers(pipeline))
    t === tile || (pipeline = pipeline_rule(contract, t, layouts, facts, op.K; stages))
    PlanSpec(t, contract, layouts, pipeline, TraversalPlan(group=tile_order(atomof(t))))
end

"""The opaque matrix tile IREE's cooperative-matrix config derives (SPIRV/KernelConfig.cpp
902-1065), aligned where it can be, else guarded; `nothing` without matrix atoms."""
function strided_tile(op::GemmOperation, facts; seeds=matrix_seeds(op.Ta))
    intrinsics = matrix_intrinsics(facts, op.Ta, op.Tb)
    isempty(intrinsics) && return nothing
    problem = (op.M, op.N, op.K); L = facts.coopmatsubgroup; contract = StridedOperands()
    for (bounds, aligned) in ((problem, true), (padded_problem(problem), true), (problem, false))
        s = deduce_schedule(bounds, intrinsics, seeds, L, contract, op.layouts, (op.Ta, op.Tb), facts, aligned)
        s === nothing || return schedule_tile(s, Cooperative{s.intrinsic...}, L, true)
    end
    nothing
end

"""The register tile of an operation: Tensile's SGEMM parameters as MMA seeds over the
outer-product atom of the device's subgroup ([`register_atom`](@ref)), fitted by IREE's
rules like a matrix tile. A guarded tile keeps Tensile's DepthU: Tensile runs the K
remainder in its tail loop, where IREE's greatest common divisor with an unaligned K
(`getBestKTileSizes`, 4 for K = 300) leaves the copies of a skinny operand (N = 1) fewer
16-byte vectors than threads."""
function register_tile(op::GemmOperation, facts)
    L = register_lanes(facts); AT = register_atom(L); contract = ScalarOperands()
    intrinsic = (atom_m(AT), atom_n(AT), 1)
    problem = (op.M, op.N, op.K)
    for (bounds, aligned) in ((problem, true), (padded_problem(problem), true), (problem, false))
        seeds = adjust_seeds(register_seeds(), bounds, intrinsic, facts.cores)
        s = optimal_schedule(bounds, intrinsic, seeds)
        aligned || (s = MMASchedule(s.intrinsic, s.m_subgroups, s.n_subgroups, s.m_tiles, s.n_tiles, seeds.k_elements))
        fitted = fit_schedule(s, x -> valid_schedule(x, bounds, L, contract, op.layouts, (op.Ta, op.Tb), Float32, 0, facts, aligned))
        fitted === nothing || return schedule_tile(fitted, AT, L, true)
    end
    throw(ArgumentError("no register tile fits this device's workgroup and shared memory"))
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
    tile_spec(spec.tile, spec.contract, op, facts; stages=(q.depth, 1 - q.store_stage), layouts=spec.layouts)
end

"""
    derive(operation, facts) -> Vector{GemmPlan}

The plans of `operation` (a [`GemmOperation`](@ref)) on a device with `facts`
(`Mantle.caps(dev)`), each valid by construction, the first the default:
- half inputs on a device with matrix atoms: where the facts know the register layout and
  the problem is Tensile's, Tensile's WMMA solution ([`known_layout_tile`](@ref)); the
  opaque tile of IREE's cooperative-matrix config ([`strided_tile`](@ref)); that tile
  with half and a quarter of the tiles per subgroup; the flexible-dimension atom covering its subgroup
  tiles ([`flexible_tile`](@ref)); and each with the other store stage;
- otherwise the register tile of Tensile's SGEMM parameters ([`register_tile`](@ref)) and
  its other store stage.
"""
function derive(op::GemmOperation, facts)
    [build(spec, op) for spec in plan_specs(op, facts)]
end
"""The specifications [`derive`](@ref) builds, in its order; with `alternatives = false`
only the first, the default."""
function plan_specs(op::GemmOperation, facts; alternatives::Bool=true)
    specs = PlanSpec[]
    add(spec) = spec === nothing || spec in specs || !fits(spec, facts) || push!(specs, spec)
    known = known_layout_tile(op, facts)
    known === nothing || add(tile_spec(known, MappedOperands(), op, facts))
    alternatives || isempty(specs) || return specs
    strided = strided_tile(op, facts)
    if strided !== nothing
        add(tile_spec(strided, StridedOperands(), op, facts))
        alternatives || return specs
        # IREE's seed adjustment halves the tiles per subgroup (GPUHeuristics.cpp 895-906): the
        # tile at one and two halvings below the derived one.
        seeds = matrix_seeds(op.Ta); p = params(strided)
        for fewer in (2, 4)
            smaller = strided_tile(op, facts; seeds=MMASeeds(seeds.subgroups, max(1, p.STM * p.STN ÷ fewer), seeds.k_elements))
            smaller === nothing || add(tile_spec(smaller, StridedOperands(), op, facts))
        end
        flexible = flexible_tile(strided, facts)
        flexible === nothing || add(tile_spec(flexible, StridedOperands(), op, facts))
    else
        add(tile_spec(register_tile(op, facts), ScalarOperands(), op, facts))
        alternatives || return specs
    end
    foreach(spec -> add(other_stage(spec, op, facts)), copy(specs))
    specs
end
