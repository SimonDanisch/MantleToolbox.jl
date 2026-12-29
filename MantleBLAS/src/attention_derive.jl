# Attention as two chained GEMMs with an online softmax between them (FlashAttention-2's
# algorithm, as IREE's `online_attention` decomposes it): per block of keys the first
# product S = Q Kᵀ, the running maximum and sum of each query row over S, P = exp(S - max),
# the rescaling of the output, and the second product O += P V. Both products are derived
# GEMM tiles (tile.jl) with the copies, shared layouts and fragments of the GEMM plans
# (`build_plan`); this file derives their tiles by IREE's attention schedule.
#
#   tiles        IREE's `deduceAttentionSchedule` (Common/GPU/GPUHeuristics.cpp 1136-1302)
#                from the device's matrix shapes, subgroup and shared budget
#   copies       Q, K and V promoted to shared memory (`promote_operands = [0, 1, 2]`,
#                LLVMGPU/KernelConfig.cpp 990), each by the GEMM's copy rule
#   pipeline     no prefetching (KernelConfig.cpp 1073-1075)
#   scores       the first product's result through shared memory where its register
#                layout is opaque (IREE's result promotion, `calculateResultSharedMemory
#                UsedInBytes`, GPUHeuristics.cpp 108-117); P likewise, as the second
#                product's A operand (`canReuseAOutputForB` false, 1167-1180, 1254-1257)

"""
    AttentionOperation(Lq, Lk, E, Ev, Tq, Tk, Tv, To, layouts, masked)

What an attention plan computes, for every head and batch: `out[:, i] = Σ_j p_ij v[:, j]`
with `p_i = softmax(scale q[:, i]ᵀ k + mask[:, i])` over `Lq` queries and `Lk` keys, `E`
the head width of `q` and `k`, `Ev` of `v` and `out`. The first product is the GEMM
`S[Lq, Lk] = Q[Lq, E] Kᵀ[E, Lk]`, the second `O[Lq, Ev] = P[Lq, Lk] V[Lk, Ev]`. `layouts`:
the contiguous dimension of `q` and `k` as the first product's operands (`:k` along the
head, `:r` along the sequence) and of `v` as the second's B (`:r` along the head, `:k`
along the keys), as [`inputlayouts`](@ref) reads a GEMM's.
"""
struct AttentionOperation
    Lq::Int
    Lk::Int
    E::Int
    Ev::Int
    Tq::DataType
    Tk::DataType
    Tv::DataType
    To::DataType
    layouts::NTuple{3,Symbol}
    masked::Bool
end
qk_problem(op::AttentionOperation) = (op.Lq, op.Lk, op.E)
pv_problem(op::AttentionOperation) = (op.Lq, op.Ev, op.Lk)

"""IREE's seeds of the second product (LLVMGPU/KernelConfig.cpp 887-889): 4 subgroups,
4 M x N tiles per subgroup, 4 K tiles."""
attention_seeds() = MMASeeds(4, 4, 4, 0)

"""
    attention_pv_schedule(problem, intrinsic, seeds) -> MMASchedule

IREE's `getOptimalAttentionPVSchedule` (GPUHeuristics.cpp 1051-1121) for the second
product: N, the head, is unrolled and not distributed over subgroups, so the tiles go to N
first by greatest common divisor, then the subgroups and the remaining tiles to M; K tiles
by `getBestKTileSizes`.
"""
function attention_pv_schedule(problem, intrinsic, seeds::MMASeeds)
    M, N, K = problem
    mtotal, ntotal = cld(M, intrinsic[1]), cld(N, intrinsic[2])
    subgroups, tiles = seeds.subgroups, seeds.tiles
    nt = gcd(ntotal, tiles); tiles ÷= nt
    ms = gcd(mtotal, subgroups); mtotal ÷= ms
    mt = gcd(mtotal, tiles)
    best = seeds.k_elements > 0 ? cld(seeds.k_elements, intrinsic[3]) : seeds.k_tiles
    MMASchedule(intrinsic, ms, 1, mt, nt, gcd(cld(K, intrinsic[3]), best))
end

"""The first product's schedule for the second's (GPUHeuristics.cpp 1224-1240): the same M
subgroups and tiles, the second's K tile as its N tiles, all of the head in K tiles (the
head is not tiled, KernelConfig.cpp 947-949)."""
qk_schedule(pv::MMASchedule, intrinsic, E) =
    MMASchedule(intrinsic, pv.m_subgroups, 1, pv.m_tiles, schedule_k(pv) ÷ intrinsic[2], cld(E, intrinsic[3]))

"""
    attention_shared_bytes(qk, pv, layouts, contract, T, padded) -> Int

Shared memory of a pair of schedules: the operands of both products as IREE counts them
(`calculateOperandsSharedMemoryUsedInBytes`, GPUHeuristics.cpp 73-106: Q and K, then P
and V), each by [`shared_tile_elements`](@ref) in the staging type `T`, padded where
`padded`, plus the promoted fp32 scores of the first product (108-117) and a factor per
query row.
"""
function attention_shared_bytes(qk::MMASchedule, pv::MMASchedule, layouts, contract, ::Type{T}, padded::Bool;
                                reuse_promotions = false) where {T}
    m, keys, e = schedule_m(qk), schedule_n(qk), schedule_k(qk)
    q = shared_tile_elements(contract, m, e, layouts[1], T, padded)
    k = shared_tile_elements(contract, keys, e, layouts[2], T, padded)
    v = shared_tile_elements(contract, schedule_n(pv), keys, layouts[3], T, padded)
    p = shared_tile_elements(contract, m, keys, :k, T, padded && !reuse_promotions)
    operands = (reuse_promotions ? max(q, k, v) : q + k + v) + p
    scores = reuse_promotions && padded ? (m - 1) * (keys | 1) + keys :
             shared_tile_elements(StridedOperands(), m, keys, :k, Float32, padded)
    votes = 0
    if contract isa SharedMatrixOperands
        # Rescale the promoted accumulator in the score buffer once softmax
        # has consumed the scores. The buffer must fit either layout.
        scores = max(scores, m * schedule_n(pv))
        # WGSL broadcasts the full-block and residue rescale votes through
        # workgroup memory.
        votes = 2 * sizeof(UInt32)
    end
    operands * sizeof(T) + (scores + m) * sizeof(Float32) + votes
end

"""
    attention_valid(pv, intrinsic, op, L, contract, T, facts, aligned) -> Bool

IREE's `isValidSchedule` of `deduceAttentionSchedule` (GPUHeuristics.cpp 1212-1270): the
second product's M and K tiles whole intrinsic tiles of the first product's M and N, both
products valid ([`valid_schedule`](@ref), IREE's `isValidMMASchedule`) and their operands,
with the promoted scores, within the shared budget. IREE takes only aligned attention to
matrix intrinsics (`mustBeAligned`), so its VectorDistribute condition on the operands'
inner vectors holds where `aligned`; a guarded tile's copies are this generator's, which
need their vectors spread evenly over the workgroup only (head width 72 is 10 or 12
vectors, which no workgroup of 32-lane subgroups divides).
"""
function attention_valid(pv::MMASchedule, intrinsic, op::AttentionOperation, L, contract, ::Type{T}, facts, aligned::Bool;
                         reuse_promotions = false) where {T}
    schedule_m(pv) % intrinsic[1] == 0 && schedule_k(pv) % intrinsic[2] == 0 || return false
    qk = qk_schedule(pv, intrinsic, op.E)
    valid_schedule(qk, qk_problem(op), L, contract, op.layouts[1:2], (op.Tq, op.Tk), T, 0, facts, aligned;
                   distributed = aligned) &&
        valid_schedule(pv, pv_problem(op), L, contract, (:k, op.layouts[3]), (T, op.Tv), T, 0, facts, aligned;
                       distributed = aligned) &&
        attention_shared_bytes(qk, pv, op.layouts, contract, T, false; reuse_promotions) <= facts.sharedbudget
end

"""
    deduce_attention_schedule(op, pairs, seeds, L, contract, T, facts, aligned; output_width) -> (qk, pv) or nothing

IREE's `deduceAttentionSchedule` (GPUHeuristics.cpp 1136-1302): the intrinsic pairs (first
product, second product) that target both products, in IREE's order (the first
product's intrinsic order, then the second's), the second product's schedule for the
first fitting pair ([`attention_pv_schedule`](@ref), [`fit_schedule`](@ref), and
[`attention_valid`](@ref)), and the first product's schedule from it. With `output_width`, keep
that many output channels in one workgroup's accumulator, as FlashAttention-2's
`compute_attn_1rowblock` does with `kHeadDim`. Splitting those channels across groups
would repeat the first product and the online softmax in each group.
"""
function deduce_attention_schedule(op::AttentionOperation, pairs, seeds, L, contract, ::Type{T}, facts, aligned::Bool;
                                   output_width::Union{Nothing,Int}=nothing, reuse_promotions = false) where {T}
    qk, pv = qk_problem(op), pv_problem(op)
    viable = [p for p in pairs if can_target(qk, p[1], L, aligned) && can_target(pv, p[2], L, aligned)]
    isempty(viable) && return nothing
    sort!(viable; lt = (x, y) -> x[1] != y[1] ? intrinsic_before(qk, x[1], y[1]) : intrinsic_before(pv, x[2], y[2]))
    for (a, b) in viable
        schedule = attention_pv_schedule(pv, b, seeds)
        if output_width !== nothing
            schedule = MMASchedule(b, schedule.m_subgroups, schedule.n_subgroups, schedule.m_tiles,
                                   cld(output_width, b[2]), schedule.k_tiles)
        end
        fitted = fit_schedule(schedule, s -> attention_valid(s, a, op, L, contract, T, facts, aligned; reuse_promotions);
                              shrink_n = output_width === nothing)
        fitted === nothing || return (qk_schedule(fitted, a, op.E), fitted)
    end
    return nothing
end

"""
    softmax_layout(rows, columns, threads, width) -> (lanes, columns per lane, rows per lane)

The threads of the online softmax over a `rows x columns` score tile: each row's columns
split over `lanes` consecutive threads, at most `width`, the lanes a subgroup shuffle
reaches, and as many as the threads give each row, each lane reducing its own columns
and then the row's lanes reducing theirs with butterfly shuffles (CUTLASS's
`iterative_softmax`, examples/41_fused_multi_head_attention/kernel_forward.h 1152-1298:
each thread its accumulator elements of a row, `reduceSameRow` across the lanes holding
the row; IREE distributes the row reductions to lanes the same way). The row groups take
the rows in turns.
"""
function softmax_layout(rows, columns, threads, width)
    lanes = 1
    while 2lanes <= width && 2lanes * rows <= threads && columns % 2lanes == 0
        lanes *= 2
    end
    (lanes, columns ÷ lanes, cld(rows, threads ÷ lanes))
end

"""
    AttentionSpec

What [`derived_attention`](@ref) builds: the first and second product's tiles, the operand
contract, the operands' contiguous dimensions, whether the shared tiles are padded, the
softmax's thread layout ([`softmax_layout`](@ref)) and which of (queries, keys, head of
q and k, head of v) the tiles divide.
"""
struct AttentionSpec
    qk::DataType
    pv::DataType
    contract::OperandContract
    layouts::NTuple{3,Symbol}
    padded::Bool
    softmax::NTuple{3,Int}
    exact::NTuple{4,Bool}
end

"""The intrinsic pairs and the contract of a register tile of outer products: the first
product's intrinsic is the atom, the second's consumes the first's columns (P's keys) a
whole atom at a time, so its K tile, like IREE's for matrix intrinsics, is a multiple of
the first product's N (`pvKTile % intrinsicAN`, GPUHeuristics.cpp 1216-1222)."""
function register_attention(L::Int)
    AT = register_atom(L)
    (AT, L, [((atom_m(AT), atom_n(AT), 1), (atom_m(AT), atom_n(AT), atom_n(AT)))], ScalarOperands(), Float32)
end

"""
    attention_spec(op, facts; shuffles) -> AttentionSpec

The plan specification of an attention on a device with `facts`: half inputs with matrix
atoms take IREE's attention schedule over the device's matrix shapes, one intrinsic for
both products (opaque accumulators match only themselves, `matchLayout`,
GPUHeuristics.cpp 1129-1165); otherwise, or where no matrix schedule fits, register tiles
of outer products ([`register_attention`](@ref)). Each first tries to keep the whole
output head in the workgroup, then allows a split head if it cannot fit. Both try the
aligned problem, IREE's padded bounds ([`padded_problem`](@ref)), and the unaligned
problem with guarded tiles. `shuffles`: the device shuffles fp32 values
within a subgroup, so a softmax row may span lanes.
"""
function attention_spec(op::AttentionOperation, facts; shuffles::Bool)
    spec = find_attention_spec(op, facts; shuffles)
    spec === nothing && throw(ArgumentError("no attention schedule fits $(op.Lq) queries, $(op.Lk) keys and heads of $(op.E) and $(op.Ev) " *
                                          "in $(facts.sharedbudget) bytes of shared memory"))
    return spec
end

function find_attention_spec(op::AttentionOperation, facts; shuffles::Bool,
                             staged::Bool = false, seeds = attention_seeds(), reuse_promotions = false)
    intrinsics = op.Tv === Float16 ? matrix_intrinsics(facts, op.Tq, op.Tk) : NTuple{3,Int}[]
    candidates = Any[]
    contract = staged ? SharedMatrixOperands() : StridedOperands()
    isempty(intrinsics) || push!(candidates, (i -> Cooperative{i...}, facts.coopmatsubgroup,
                                              [(i, i) for i in intrinsics], contract, Float16))
    if !staged
        # A narrower register tile needs less shared memory for the whole head.
        for lanes in register_lanes(facts):-32:32
            AT, L, pairs, contract, T = register_attention(lanes)
            push!(candidates, (i -> AT, L, pairs, contract, T))
        end
    end
    staged && (seeds = MMASeeds(1, seeds.tiles, seeds.k_tiles, seeds.k_elements))
    width = shuffles ? min(facts.subgroup, facts.coopmatsubgroup) : 1
    for (atom, L, pairs, contract, T) in candidates
        reuse = reuse_promotions && contract isa StridedOperands
        problem = (op.Lq, op.Lk, op.E, op.Ev)
        padded = padded_problem(problem)
        for output_width in (op.Ev, nothing), (bounds, aligned) in ((problem, true), (padded, true), (problem, false))
            o = AttentionOperation(bounds..., op.Tq, op.Tk, op.Tv, op.To, op.layouts, op.masked)
            r = deduce_attention_schedule(o, pairs, seeds, L, contract, T, facts, aligned;
                                          output_width, reuse_promotions = reuse)
            r === nothing && continue
            qk, pv = r
            AT = atom(qk.intrinsic)
            exact = (op.Lq % schedule_m(qk) == 0, op.Lk % schedule_n(qk) == 0,
                     op.E % schedule_k(qk) == 0, op.Ev % schedule_n(pv) == 0)
            qt = GemmTile{AT,qk.m_tiles,qk.n_tiles,qk.m_subgroups,1,qk.k_tiles,L,exact[1] && exact[2] && exact[3],Int32}
            pt = GemmTile{AT,pv.m_tiles,pv.n_tiles,pv.m_subgroups,1,schedule_k(pv) ÷ atom_k(AT),L,
                          exact[1] && exact[2] && exact[4],Int32}
            # IREE's bank-conflict padding where the padded buffers fit (GPUReduceBankConflicts.cpp 170-186).
            pad = attention_shared_bytes(qk, pv, op.layouts, contract, T, true;
                                         reuse_promotions = reuse) <= facts.sharedbudget
            softmax = softmax_layout(bm(qt), bn(qt), wgsize(qt), width)
            return AttentionSpec(qt, pt, contract, op.layouts, pad, softmax, exact)
        end
    end
    return nothing
end

"""Select the generated online attention where adapter timings favor it."""
function tuned_staged_attention_spec(dev, op::AttentionOperation, facts, heads, batches)
    op.masked && return nothing
    (op.Tq, op.Tk, op.Tv, op.To) == (Float16, Float16, Float16, Float16) || return nothing
    for row in STAGED_MATRIX_SCHEDULES
        staged_adapter_matches(dev, facts, row) || continue
        for schedule in get(row, "online_attention", ())
            op.layouts == Tuple(Symbol.(schedule["layouts"])) || continue
            (op.Lq, op.Lk, op.E, op.Ev, heads, batches) in Tuple.(schedule["problems"]) || continue
            # The matrix-width probe also verifies that subgroup operations
            # run with every invocation of this workgroup in one subgroup.
            seeds = MMASeeds(1, schedule["tiles"], schedule["k_tiles"], 0)
            return find_attention_spec(op, facts; shuffles = true, staged = true, seeds)
        end
    end
    return nothing
end

"""
The two products of a workgroup-scope attention. QK has shape
`(rows, keys, depth)`, and PV has shape `(rows, values, keys)`.
"""
struct WorkgroupAttentionSpec
    rows::Int
    keys::Int
    depth::Int
    values::Int
    threads::Int
end

"""Partition whole key tiles using the llama.cpp Vulkan attention launch rule.
Aim for two workgroups per shader core and recompute the count after rounding
the chunk to a whole tile, so every launched split has work."""
function attention_key_partition(groups, Lk, tile, cores)
    target = 2 * cores
    want = max(1, target ÷ groups)
    blocks = cld(Lk, tile)
    chunk = max(1, cld(blocks, want)) * tile
    return (chunk, max(1, cld(Lk, chunk)))
end

"""
Derive workgroup-scope products from the reported matrix granularities. Like the CuTe
DSL Hopper FMHA builder, form the second MMA by interchanging the head and key axes
of the first. Keep both head axes whole and round each to its product's granularity.
With the output head covered by one fragment, spend IREE's attention unroll budget
on query rows. Use a single key granule so only that slice of scores and softmax is
live alongside the output. Limit the query tile to leave at least one group per core
when the problem has enough independent query blocks.
"""
function workgroup_attention_spec(op::AttentionOperation, facts, slabs::Integer)
    if op.masked || iszero(min(op.Lq, op.Lk, op.E, op.Ev)) || op.layouts != (:k, :k, :r) ||
       (op.Tq, op.Tk, op.Tv) != (Float16, Float16, Float16) || op.To ∉ (Float16, Float32)
        return nothing
    end
    # Vulkan reports a single flexible-dimension limit for subgroup and workgroup
    # matrices. Each entry in the subgroup ranges carries that same device limit.
    limit = maximum(r -> r.max_dimension, facts.shape_ranges; init = 0)
    seeds = attention_seeds()
    target = seeds.subgroups * facts.coopmatsubgroup
    best = nothing
    best_rank = nothing
    for (threads, mg, ng, kg) in facts.wggran
        threads <= facts.workgrouplimit || continue
        # A key tile is an N dimension of QK and a K dimension of PV.
        keys = lcm(ng, kg)
        # A half-precision output is converted to MatrixA for the store.
        value_granule = op.To === Float16 ? keys : ng
        depth, values = cld(op.E, kg) * kg, cld(op.Ev, value_granule) * value_granule
        max(depth, values, keys, mg) <= limit || continue
        tiles = min(seeds.tiles, cld(op.Lq, mg), limit ÷ mg)
        while tiles > 1 && cld(op.Lq, tiles * mg) * slabs < facts.cores
            tiles -= 1
        end
        rows = tiles * mg
        cld(op.Lq, rows) * slabs >= facts.cores || continue
        rank = (depth + values - op.E - op.Ev, abs(threads - target))
        if best_rank === nothing || rank < best_rank
            best = WorkgroupAttentionSpec(rows, keys, depth, values, threads)
            best_rank = rank
        end
    end
    return best
end

"""
    AttentionPlan{QK,PV,Scores,Softmax,Exact}

The one plan an attention kernel lowers: the [`GemmPlan`](@ref)s of the first product (Q
as A, K as B) and the second (P as A, V as B), each with its copies, shared layouts and
tiled MMA; the promoted scores' shared layout `Scores`; the softmax's thread layout
([`softmax_layout`](@ref)); which of (queries, keys, head of q and k, head of v) the
tiles divide.
"""
struct AttentionPlan{QK,PV,Scores,Softmax,Exact}
    qk::QK
    pv::PV
end
score_layout(::AttentionPlan{QK,PV,S}) where {QK,PV,S} = S
softmax_params(::AttentionPlan{QK,PV,S,X}) where {QK,PV,S,X} = X
attention_exact(::AttentionPlan{QK,PV,S,X,E}) where {QK,PV,S,X,E} = E

"""The plans of an attention specification's tiles: both products copy each tile before
multiplying it (IREE turns prefetching off for attention, LLVMGPU/KernelConfig.cpp
1073-1075); P, the softmax's output, keeps the identity layout of the scores, keys
innermost, as the second product's A."""
function build_attention(qt, pt, contract, layouts, inputs, padded, softmax, exact, compact)
    pipeline(tile) = (ka = params(tile).KA;
        PipelinePlan(; depth = 0, store_stage = 1, phases = ka, operand_slots = ka, order = :pipeliner))
    traversal = TraversalPlan(group = 1)
    qk = build_plan(qt, contract, layouts[1:2], inputs[1:2], pipeline(qt), traversal, padded)
    pv = build_plan(pt, contract, (:k, layouts[3]), (stagingtype(pt), inputs[3]), pipeline(pt), traversal, padded)
    if compact
        # Softmax writes consecutive vectors into P. Retain the identity layout
        # for this internal operand and pad the global promotions separately.
        shape = (bm(pt), bk(pt))
        destination = Layout(shape, (last(shape), 1))
        left = operand_copy(pt, :A, stagingtype(pt), destination; order = :k)
        # Promote four consecutive halves together. A 128-bit global copy
        # feeds two shared stores, with both matrix products using that unit
        # so the key and value promotions can alias the same allocation.
        qk = GemmPlan(qt, qk.copy_a, qk.copy_b; matrix = qk.matrix, pipeline = qk.pipeline,
                      traversal, storage_type = V4h)
        pv = GemmPlan(pt, left, pv.copy_b; matrix = pv.matrix, pipeline = pv.pipeline,
                      traversal, storage_type = V4h)
    end
    validate_plan(qk); validate_plan(pv)
    # The softmax consumes scalar words from different rows in parallel. Use the
    # smallest stride relatively prime to the number of banks (one pad element
    # for an even tile), independently of the 16-byte matrix operand alignment.
    scores = compact && padded ? Layout((bm(qt), bn(qt)), (bn(qt) | 1, 1)) :
        shared_tile(StridedOperands(), bm(qt), bn(qt), :k, Float32, padded)
    AttentionPlan{typeof(qk),typeof(pv),scores,softmax,exact}(qk, pv)
end
# The layout algebra derives a plan once per specification, when this method specializes.
@generated derived_attention(::Type{QT}, ::Type{PT}, ::C, ::Val{L}, ::Type{Tq}, ::Type{Tk}, ::Type{Tv},
                             ::Val{D}, ::Val{S}, ::Val{X}, ::Val{Compact}) where {QT,PT,C,L,Tq,Tk,Tv,D,S,X,Compact} =
    build_attention(QT, PT, C.instance, L, (Tq, Tk, Tv), D, S, X, Compact)
build(spec::AttentionSpec, op::AttentionOperation; compact = false) =
    derived_attention(spec.qk, spec.pv, spec.contract, Val(spec.layouts), op.Tq, op.Tk, op.Tv,
                      Val(spec.padded), Val(spec.softmax), Val(spec.exact), Val(compact))
