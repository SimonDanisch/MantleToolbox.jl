# ── selection ────────────────────────────────────────────────────────────────

"""
    ExecutionChoice(plan, splits)

A [`GemmPlan`](@ref) and its split-K count. Entries of this type in
`gemm!(...; ranking=...)` keep both exactly; an entry that is illegal for the current
operation is skipped. Timing rankings apply to the operation measured. The `.config`
field preserves the supplied plan; internal preparation metadata is not part of choice
identity.
"""
struct ExecutionChoice{Recipe,Proof}
    config::Recipe
    splits::Int
    prepared::Proof
    function ExecutionChoice{R,P}(recipe,splits,proof) where {R,P}
        splits >= 1 || throw(ArgumentError("splits must be positive"))
        new{R,P}(recipe,Int(splits),proof)
    end
end
ExecutionChoice(plan::GemmPlan,splits::Integer) =
    ExecutionChoice{typeof(plan),Nothing}(plan,splits,nothing)
Base.:(==)(a::ExecutionChoice,b::ExecutionChoice) = a.config==b.config && a.splits==b.splits
Base.isequal(a::ExecutionChoice,b::ExecutionChoice) = isequal(a.config,b.config) && a.splits==b.splits
Base.hash(c::ExecutionChoice,h::UInt) = hash((c.config,c.splits),h)
execution_recipe(choice::ExecutionChoice)=choice.prepared===nothing ? choice.config : choice.prepared

function inputlayouts(A, B)
    a = gemmstrides(A); b = gemmstrides(B)
    # Strided operands keep the default shared orientation and element gathers.
    la = contiguous(a[3], a[4]); lb = contiguous(b[4], b[3])
    return (la === :none ? :r : la, lb === :none ? :k : lb)
end

guardedoutput(output, β=0f0) = !iszero(β) || !wideok(output, (output[3], output[4]))

"""
    splitsfor(tile, buffers, facts, M, N, K) -> Int
    splitsfor(plan, facts, M, N, K) -> Int

How many ranges to split K into: enough for one to four workgroups per core, depending
on tile area, at most 8, each range at least 4 K blocks. Single-buffered, unstaggered
plans only. One workgroup per core was too few: 4096x64x4096 in fp16 on a 7900 XTX ran
28.6 TFLOPS at 2 splits and 35.6 at 4.
"""
function splitsfor(tile::Type{<:GemmTile}, buffers, facts, M, N, K)
    buffers == 1 || return 1
    t = tiles(tile, M, N); cores = max(facts.cores, 1)
    # Large tiles carry enough work to avoid additional partial writes/reduction
    # once every core is occupied. Small tiles need more groups to hide latency:
    # 4096x64x4096 on the RTX drops from 22 to 16 TFLOPS without splitting.
    target = clamp(cld(128 * 128, bm(tile) * bn(tile)), 1, 4) * cores
    t >= target && return 1
    blocks = cld(K, bk(tile))
    return clamp(min(cld(target, t), blocks ÷ 4), 1, 8)
end
splitsfor(plan::GemmPlan, facts, M, N, K) = traversal_params(plan.traversal).stagger > 0 ? 1 :
    splitsfor(plan_tile(plan), plan_buffers(plan), facts, M, N, K)

"""The prepared choice of `plan` and `splits` for this operation, or `nothing` where the plan
refuses it ([`plan_refusal`](@ref))."""
function prepare_execution(plan::GemmPlan,splits,dev,C,A,B;β=0f0)
    facts=plan_facts(dev,plan)
    plan_refusal(plan,C,A,B,splits,facts,β)===nothing || return nothing
    proof=proved_plan(plan,A,B,facts.address_index)
    ExecutionChoice{typeof(plan),typeof(proof)}(plan,splits,proof)
end
prepare_execution(choice::ExecutionChoice,dev,C,A,B;β=0f0) = prepare_execution(choice.config,choice.splits,dev,C,A,B;β)
prepare_execution(plan::GemmPlan,dev,C,A,B;β=0f0) = prepare_execution(plan,1,dev,C,A,B;β)

"""
    derivedexecution(dev, C, A, B; β) -> ExecutionChoice

The choice `gemm!` makes without a tuning or ranking: the first derived plan
([`derive`](@ref)) that runs this operation, with its split count, else unsplit.
"""
derivedexecution(dev,C,A,B;β=0f0) = derivedexecution(dev,GemmOperation(C,A,B;β),(C,A,B);β)
"""The first derived plan of the operation `op` (a [`GemmOperation`](@ref), or an operation
of one, [`gemm_operation`](@ref)) that runs on its `operands` (what `prepare_execution`
takes after the device), with its split count, else unsplit."""
function derivedexecution(dev,op,operands::Tuple;β=0f0)
    facts=Mantle.caps(dev); g=gemm_operation(op)
    if op isa GemmOperation && g.Ta === g.Tb === Float16
        staged = staged_matrix_facts(dev, facts)
        if staged !== nothing
            spec = tuned_staged_matrix_spec(dev, g, staged)
            if spec !== nothing
                plan = build(spec, op)
                choice = prepare_execution(plan, 1, dev, operands...; β)
                choice === nothing || return choice
            end
        end
    end
    # The default alone first: deriving the alternatives costs as much again.
    for alternatives in (false,true), spec in plan_specs(g,facts;alternatives,seeding=operation_seeds(op))
        plan=build(spec,op)
        for splits in unique((splitsfor(plan,facts,g.M,g.N,g.K),1))
            choice=prepare_execution(plan,splits,dev,operands...;β)
            choice===nothing || return choice
        end
    end
    throw(ArgumentError("no derived GEMM plan runs this $(g.M)x$(g.N)x$(g.K) product on $(Mantle.devicename(dev))"))
end
"The GEMM an operation multiplies: a [`GemmOperation`](@ref) is its own."
gemm_operation(op::GemmOperation) = op
"The seeds of an operation's opaque matrix tiles, by its kind: a GEMM's [`matrix_seeds`](@ref)."
operation_seeds(::GemmOperation) = matrix_seeds

"""The first entry of an explicit `ranking` (plans, run unsplit, or execution choices) that
runs this operation, else the derived choice."""
function rankedexecution(dev,C,A,B,ranking;β=0f0)
    Mantle.refuseretired(dev)
    for entry in ranking
        choice=prepare_execution(entry,dev,C,A,B;β)
        choice===nothing || return choice
    end
    derivedexecution(dev,C,A,B;β)
end

"""
    gemm!(C, A, B; α = 1, β = 0, bias = nothing, epi = identity, ranking = nothing) -> C

`C = epi.(α * A * B + β * C .+ bias)` on `C`'s device: the first entry of `ranking` that
runs the operation, else a tuned choice for the device's facts (installed by `tune`, or
read from the package's table, [`load_tuning!`](@ref)), else the first derived plan
([`derive`](@ref)), K split ([`splitsfor`](@ref)) when the output has too few tiles to fill
the device. The output must not alias either input, which remains read-only during the
product.
"""
function gemm!(C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity, ranking = nothing)
    M, N, K = checkdims(C, A, B)
    (M == 0 || N == 0) && return C
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1]))
    if N == 1 && gemvok(A)
        launch!(dev, gemv_launches(C, A, B, gemvpolicy(dev, M, K, eltype(A)); α, β, bias, epi))
        return C
    end
    choice = selectexecution(dev,C,A,B,M,N,K; α,β,bias,epi,ranking)
    launches = ranking === nothing ? peeled_column_launches(dev, choice, C, A, B; α, β, bias, epi) : nothing
    launches === nothing && (launches = gemm_launches(choice, C, A, B; α, β, bias, epi))
    launch!(dev, launches)
    return C
end

function Mantle.accelerated_mul!(C, A, B, α::T, β::T) where {T<:Union{Float16,Float32}}
    size(A, 2) == 0 && return nothing
    for x in (C, A, B)
        eltype(x) <: Union{Float16,Float32} && gemmstrides(x) !== nothing || return nothing
    end
    dest = ndims(C) == 1 ? reshape(C, length(C), 1) : C
    lhs = ndims(A) == 1 ? reshape(A, length(A), 1) : A
    gemm!(dest, lhs, B; α, β)
    return C
end

"""
    gemm_dispatch!(graph, C, A, B; name, α = 1, β = 0, bias = nothing, epi = identity, ranking = nothing)

Declare the same product as [`gemm!`](@ref) in a Mantle graph. The graph owns the
transient split-K workspace.
"""
function gemm_dispatch!(g, C, A, B; name, α = 1f0, β = 0f0, bias = nothing, epi = identity, ranking = nothing)
    M, N, K = checkdims(C, A, B)
    (M == 0 || N == 0) && return C
    dev = g.dev
    if N == 1 && gemvok(A)
        policy = gemvpolicy(dev, M, K, eltype(A))
        if policy isa LocalGemv
            launches = gemv_launches(C, A, B, policy; α, β, bias, epi, device = dev)
        else
            partials = Mantle.Transient.Buffer(g, Float32, (M, 1, policy))
            launches = gemv_launches(C, A, B, policy; α, β, bias, epi, partials)
        end
    else
        choice = selectexecution(dev,C,A,B,M,N,K; α,β,bias,epi,ranking)
        partials = choice.splits == 1 ? nothing : Mantle.Transient.Buffer(g, Float32, (M, N, choice.splits))
        launches = ranking === nothing ? peeled_column_launches(dev, choice, C, A, B; α, β, bias, epi) : nothing
        launches === nothing && (launches = gemm_launches(choice, C, A, B; α, β, bias, epi, partials, device = dev))
    end
    Mantle.dispatchlaunches!(g, launches; name)
    return C
end

"""Declare independent dense GEMMs over the operands' trailing dimensions."""
function batched_gemm_dispatch!(g, C, A, B; name)
    batch = Base.tail(Base.tail(size(C)))
    batch == Base.tail(Base.tail(size(A))) == Base.tail(Base.tail(size(B))) ||
        throw(DimensionMismatch("batched GEMM batch dimensions"))
    count = prod(batch)
    m, n = size(C, 1), size(C, 2)
    k = size(A, 2)
    size(A, 1) == m && (size(B, 1), size(B, 2)) == (k, n) ||
        throw(DimensionMismatch("batched GEMM matrix dimensions"))
    (count == 0 || m == 0 || n == 0) && return C
    cd, ad, bd = (m, n), (m, k), (k, n)
    strides = map(prod, (cd, ad, bd))
    mats = (C, A, B)
    slab(x, dims, stride, i) = Mantle.viewof(x, dims; offset = stride * i)
    dims = (cd, ad, bd)
    # Distinct slabs need the same vector alignment as the slab used to plan
    # the launch. The global group number and offsets use Int32.
    address_limit = typemax(Mantle.caps(g.dev).address_index)
    fits = all(zip(mats, strides)) do (x, stride)
        bytes = sizeof(eltype(x))
        length(x) <= typemax(Int32) && Int128(length(x)) * bytes <= address_limit &&
            Int128(stride) * bytes % 16 == 0
    end
    if fits && count > 1
        c, a, b = map((x, d, s) -> slab(x, d, s, 0), mats, dims, strides)
        dev = g.dev
        p, static = batched_gemm_plan(dev, c, a, b, m, n, k, count)
        blocks = tiles(plan_tile(prepared_recipe(p)), m, n)
        if Int128(blocks) * count <= typemax(Int32)
            batchargs = BatchedGemmStrides(Mantle.FastDiv32(Int32(blocks)), map(Int32, strides)...)
            l = launch(p, (C, 1, 1, m), (A, 1, 1, m), (B, 1, 1, k), (m, n, k);
                       device = dev, batch = batchargs, static)
            work = KernelLaunch(l.kern, l.args, l.ndrange * count, l.group)
            Mantle.dispatchlaunches!(g, (work,); name)
            return C
        end
    end
    for i in 0:count-1
        c, a, b = map((x, d, s) -> slab(x, d, s, i), mats, dims, strides)
        gemm_dispatch!(g, c, a, b; name = "$name.$i")
    end
    return C
end

struct BatchedGemmOperation
    gemm::GemmOperation
    count::Int
end
gemm_operation(op::BatchedGemmOperation) = op.gemm
build(spec::PlanSpec, op::BatchedGemmOperation) = build(spec, op.gemm)

function batched_gemm_plan(dev, C, A, B, m, n, k, count)
    caps = Mantle.caps(dev)
    op = GemmOperation(C, A, B)
    batched = BatchedGemmOperation(op, count)
    tuned = storedchoice(dev, batched, nothing, identity)
    if tuned !== nothing && tuned.splits == 1
        choice = prepare_execution(build(tuned.spec, batched), 1, dev, C, A, B)
        choice === nothing || return choice.prepared, tuned.static
    end
    # Each slab contributes independent output tiles to the same grid.
    # Derive the tile with the corresponding share of the device's cores.
    facts = Mantle.DeviceCaps(caps; cores = cld(caps.cores, count))
    for spec in plan_specs(op, facts; alternatives = false)
        choice = prepare_execution(build(spec, op), 1, dev, C, A, B)
        choice === nothing || return choice.prepared, false
    end
    choice = selectexecution(dev, C, A, B, m, n, k; α = 1f0, β = 0f0, bias = nothing, epi = identity)
    return prepare_plan(choice.config, C, A, B; device = dev), false
end

column_slice(x, first, count) = nothing
column_slice(x::AbstractMatrix, first, count) = view(x, :, (first + 1):(first + count))
function column_slice(x::Union{Mantle.Buffer,Mantle.TransientBuffer,Mantle.ResourceView}, first, count)
    return Mantle.viewof(x, (size(x, 1), count); offset = first * size(x, 1))
end

"""Peel a partial N tile so the full tiles can use their regular copy pipeline.
Both launches use the normal generator, and column slices have no data movement."""
function peeled_column_launches(dev, choice, C, A, B; α, β, bias, epi)
    choice.splits == 1 && shared_matrix_operands(choice.config) && iszero(β) || return nothing
    choice.config.copy_a.source isa Layout || return nothing
    facts = staged_matrix_facts(dev)
    facts === nothing && return nothing
    op = GemmOperation(C, A, B)
    policy = tuned_column_peeling(dev, op, facts)
    policy === nothing && return nothing
    columns = policy["tile"][2]
    nfull = fld(op.N, columns) * columns
    0 < nfull < op.N || return nothing
    cfull = column_slice(C, 0, nfull); ctail = column_slice(C, nfull, op.N - nfull)
    bfull = column_slice(B, 0, nfull); btail = column_slice(B, nfull, op.N - nfull)
    all(x -> x !== nothing && gemmstrides(x) !== nothing, (cfull, ctail, bfull, btail)) || return nothing

    inner = GemmOperation(cfull, A, bfull)
    contract = SharedMatrixOperands()
    seeds = MMASeeds(get(policy, "subgroups", 1), policy["tiles"], policy["k_tiles"], 0)
    tile = strided_tile(inner, facts; seeds, contract,
                        transpose_schedule = get(policy, "transpose_schedule", false))
    tile === nothing && return nothing
    (bm(tile), bn(tile), bk(tile)) == Tuple(policy["tile"]) || return nothing
    stages = (policy["depth"], policy["store_stage"], Symbol(policy["order"]))
    spec = with_group(tile_spec(tile, contract, inner, facts; stages), policy["group"])
    isexact(spec.tile) && fits(spec, facts) || return nothing
    full = prepare_execution(build(spec, inner), 1, dev, cfull, A, bfull; β)
    full === nothing && return nothing
    tail = selectexecution(dev, ctail, A, btail, op.M, op.N - nfull, op.K; α, β, bias, epi)
    tail.splits == 1 || return nothing
    return (only(gemm_launches(full, cfull, A, bfull; device = dev, α, β, bias, epi)),
            only(gemm_launches(tail, ctail, A, btail; device = dev, α, β, bias, epi)))
end

"""
    gemm_launches(choice, C, A, B; partials = nothing, α, β, bias, epi) -> Vector{KernelLaunch}

The launches of `choice` for `C = epi.(α * A * B + β * C .+ bias)`. A split product writes
the caller's `partials`, else fp32 planes it owns (`Mantle.splitscratch`): two programs
never share them.
"""
function gemm_launches(choice::ExecutionChoice, C, A, B; device = Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])), kwargs...)
    recipe = execution_recipe(choice)
    product_launches((; kw...) -> launch(recipe, C, A, B; device, kw...), gemmstrides(C), C, choice.splits, size(C); kwargs...)
end

"""
    product_launches(product, c, owner, splits, (M, N); partials = nothing, α, β, bias, biasdim, epi)

The launches of a product of `splits` K ranges into the output `c` (a `gemmstrides`
tuple): `product(; kwargs...)`, the product's [`KernelLaunch`](@ref), alone, or writing
fp32 `partials` (by default planes `owner`'s device owns, `Mantle.splitscratch`) summed into
`c` with the epilogue by [`reduce_launch`](@ref).
"""
function product_launches(product, c, owner, splits, (M, N); partials = nothing,
                          α = 1f0, β = 0f0, bias = nothing, biasdim = Val(1), epi = identity)
    splits == 1 && return [product(; α, β, bias, biasdim, epi)]
    P = partials === nothing ? Mantle.splitscratch(owner, M, N, splits) : partials
    return [product(; splits, partials = P),
            reduce_launch(c, P; α, β, bias, biasdim, epi)]
end

function selectexecution(dev,C,A,B,M,N,K; α=1f0,β=0f0,bias=nothing,epi=identity,ranking=nothing)
    ranking === nothing || return rankedexecution(dev,C,A,B,ranking;β)
    if Float32(α) == 1f0 && iszero(Float32(β))
        measured = measuredchoice(dev,C,A,B; bias, epi)
        measured === nothing || return measured
    end
    derivedexecution(dev,C,A,B;β)
end

"""
    gemvsplits(caps, M, K, T) -> Int

K ranges for a matrix-vector product: about one workgroup per core over the row blocks,
each range at least 64 columns, a power of two. At 4096 x 4096 fp16 on a 7900 XTX 32,
64 and 128 splits ran 0.83, 0.98 and 0.83 TFLOPS.
"""
function gemvsplits(caps, M, K, ::Type{T}) where {T}
    nrb = cld(cld(M, gemv_rows(T)), 256)
    S = nextpow(2, cld(max(caps.cores, 1), nrb))
    return clamp(S, 1, max(1, K ÷ 64))
end
