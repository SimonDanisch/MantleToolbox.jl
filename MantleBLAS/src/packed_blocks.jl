# A mixed-input copy atom for formats packed along the reduction dimension.
# The decoder belongs to the format. The GEMM derives the tile, copy
# partition, shared layout, and pipeline just as it does for dense weights.
struct BlockPackedWeights{A,D}
    arrays::A
    decode::D
    dims::Tuple{Int,Int}
    keys::Tuple{Int,Int}
    format::Symbol
end
Base.size(w::BlockPackedWeights) = w.dims
Base.size(w::BlockPackedWeights, d::Int) = d <= 2 ? w.dims[d] : 1
Base.eltype(::BlockPackedWeights) = Float16
gemvok(::BlockPackedWeights) = false

struct BlockPackedSource end
source_storage_type(::BlockPackedSource, tile) = stagingtype(tile) === Float16 ? V4h : V4f
source_names(::BlockPackedSource) = (:decode_weight, :weight_arrays, :packed_k)
source_matches(::BlockPackedSource, op, shape) = op === :A
operand_element_type(::BlockPackedSource, storage) = Float16
source_setup(::BlockPackedSource, access, t) = nothing

@generated function with_packed_copy(::Val{P}, ::Val{Owner}, ::Val{Source}) where {P,Owner,Source}
    tile = plan_tile(P)
    # The decoder owns one row at a time. Register tiles read across rows.
    store = SharedStore(atomof(tile) <: OuterProduct ? 1 : nothing)
    a = CopyPlan(Owner, Source, P.copy_a.destination,
                 GlobalLoad(shape_size(layout_shape(Owner.layout)[2]); bounds = copy_bounds(isexact(tile))), store)
    GemmPlan(tile, a, P.copy_b; matrix = P.matrix, pipeline = P.pipeline, traversal = P.traversal,
             storage_elements = plan_placement(P))
end

function source_fetch!(::BlockPackedSource, setup, t, rep)
    (; chunk, W, access) = t
    row = Symbol(:decoded_row_, t.tag, rep)
    key = Symbol(:decoded_key_, t.tag, rep)
    data = Symbol(:decoded_weights_, t.tag, rep)
    push!(setup.args, :($row = tm + $(t.row(0, rep))))
    decode = :(decode_weight((A, weight_arrays...), $row, $key, packed_k))
    zeroes = ntuple(_ -> ntuple(_ -> VecElement(Float16(0)), Val(4)), W)
    weights = access isa Interior ? decode : :($row < M && $key < K ? $decode : $zeroes)
    body = Expr(:block, :($key = kf + $(t.kk(0, rep))), :($data = $weights))
    for w in 0:W-1
        v = w * chunk
        push!(body.args, :($(t.fetched(rep, v)) = tosmem($(stagingtype(t.tile)), $data[$(w+1)])))
    end
    return body
end

function block_packed_ownership(tile, (run, span))
    m, k = bm(tile), bk(tile)
    k % span == 0 && run % (sizeof(V4h) ÷ sizeof(Float16)) == 0 || return nothing
    grid = Layout((span ÷ (2run), m, k ÷ span), (run * m, 1, span * m))
    threads = wgsize(tile)
    blocks = layout_size(grid)
    blocks % threads == 0 || return nothing
    partition = divisible_composition(grid, Layout((threads, blocks ÷ threads)))
    partition === nothing && return nothing
    values = Layout((run, 2), (m, (span ÷ 2) * m))
    return LogicalMap(make_layout(layout_mode(partition, 1), values, layout_mode(partition, 2)), (m, k))
end

function block_packed_specs(op, facts, keys; alternatives = false, matrix_only = false)
    # Promote at least a full packed block, just as a dense K tile has to cover
    # the reduction depth of an MMA atom. Preserve IREE's other size-class seeds.
    seeding = bounds -> begin
        s = matrix_seeds(bounds)
        MMASeeds(s.subgroups, s.tiles, s.k_tiles, max(s.k_elements, last(keys)))
    end
    specs = PlanSpec[]
    for spec in plan_specs(op, facts; alternatives, matrix_only = true, seeding)
        # A packed load expands into many more registers than it reads. Decode
        # just before storing the current tile as in a single-stage collective.
        staged = tile_spec(spec.tile, spec.contract, op, facts; stages = (0, 1, :pipeliner))
        candidate = PlanSpec(staged.tile, staged.contract, staged.layouts, staged.pipeline,
                             spec.traversal, staged.padded)
        candidate in specs || push!(specs, candidate)
    end
    if !matrix_only && (alternatives || isempty(matrix_intrinsics(facts, op.Ta, op.Tb)))
        # Each copy decodes both halves of a packed block in one K tile.
        accepts = tile -> block_packed_ownership(tile, keys) !== nothing
        tile = fit_register_tile(op, facts; min_k=last(keys), accepts)
        tile === nothing || push!(specs, tile_spec(tile, ScalarOperands(), op, facts; stages=(0, 1, :pipeliner)))
    end
    return specs
end

function prepare_execution(plan::GemmPlan, splits, dev, C, A::BlockPackedWeights, B; β = 0f0)
    plan.copy_a.source isa BlockPackedSource || return nothing
    c, b = gemmstrides(C), gemmstrides(B)
    (b === nothing || c === nothing) && return nothing
    m, n, k = checkdims(C, A, B)
    a = (first(A.arrays), 1, k, 1)
    facts = Mantle.caps(dev)
    all(x -> length(x) <= typemax(Int32) &&
             Int128(length(x)) * sizeof(eltype(x)) <= typemax(facts.address_index), A.arrays) || return nothing
    operand_refusal(plan, c, a, b, (m, n, k), splits, facts, β) === nothing || return nothing
    vb, ub = plan_copy_access(plan.copy_b, b, (b[4], b[3]), (n, k), eltype(B))
    proof = prepared_plan(Val(plan), Val(false), plan_flag(vb), Val(false), plan_flag(ub), facts.address_index)
    return ExecutionChoice{typeof(plan),typeof(proof)}(plan, splits, proof)
end

struct BlockPackedOperation
    gemm::GemmOperation
    keys::Tuple{Int,Int}
    format::Symbol
end
gemm_operation(op::BlockPackedOperation) = op.gemm

function BlockPackedOperation(C, A::BlockPackedWeights, B; β = 0f0)
    m, n, k = checkdims(C, A, B)
    b, c = gemmstrides(B), gemmstrides(C)
    (b === nothing || c === nothing) && return nothing
    layout_b = contiguous(b[4], b[3])
    op = GemmOperation(m, n, k, Float16, eltype(B), eltype(C),
                       (:k, layout_b === :none ? :k : layout_b), guardedoutput(c, β))
    return BlockPackedOperation(op, A.keys, A.format)
end

function build(spec::PlanSpec, op::BlockPackedOperation)
    owner = block_packed_ownership(spec.tile, op.keys)
    owner === nothing && return nothing
    return with_packed_copy(Val(build(spec, op.gemm)), Val(owner), Val(BlockPackedSource()))
end

function tuning_plans(dev, C, A::BlockPackedWeights, B; alternatives = true, β = 0f0, matrix_only = false)
    m, n, k = checkdims(C, A, B)
    k % last(A.keys) == 0 && minimum((m, n, k)) > 0 || return GemmPlan[]
    op = BlockPackedOperation(C, A, B; β)
    op === nothing && return GemmPlan[]
    facts = Mantle.DeviceCaps(Mantle.caps(dev); mapped_matrix = false)
    plans = GemmPlan[]
    for spec in block_packed_specs(op.gemm, facts, op.keys; alternatives, matrix_only)
        plan = build(spec, op)
        plan === nothing || push!(plans, plan)
    end
    return plans
end

function derived_block_packed(dev, C, A, B; β = 0f0, matrix_only = false)
    m, n, k = checkdims(C, A, B)
    for alternatives in (false, true), plan in tuning_plans(dev, C, A, B; alternatives, β, matrix_only)
        splits = splitsfor(plan, plan_facts(dev, plan), m, n, k)
        for count in (splits == 1 ? (1,) : (splits, 1))
            choice = prepare_execution(plan, count, dev, C, A, B; β)
            choice === nothing || return choice
        end
    end
    return nothing
end

function derivedexecution(dev, C, A::BlockPackedWeights, B; β = 0f0)
    choice = derived_block_packed(dev, C, A, B; β)
    choice === nothing && throw(UnsupportedPlan("no generated $(A.format) plan for this product"))
    return choice
end

function block_packed_execution(dev, C, A::BlockPackedWeights, B; epi = identity, matrix_only = false)
    measured = measuredchoice(dev, C, A, B; epi)
    if measured !== nothing && (!matrix_only || atomof(plan_tile(measured.config)) <: Cooperative)
        return measured
    end
    return derived_block_packed(dev, C, A, B; matrix_only)
end

function gemm_launches(choice::ExecutionChoice, C, A::BlockPackedWeights, B;
                       device = Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])), kwargs...)
    c, b = gemmstrides(C), gemmstrides(B)
    a = (first(A.arrays), 1, size(A, 2), 1)
    source = (A.decode, Base.tail(A.arrays), Int32(size(A, 2)))
    product(; kw...) = launch(execution_recipe(choice), c, a, b, checkdims(C, A, B), source; device, kw...)
    return product_launches(product, c, C, choice.splits, size(C); kwargs...)
end
