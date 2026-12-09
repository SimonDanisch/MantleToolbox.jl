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
    facts=Mantle.caps(dev)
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
function derivedexecution(dev,C,A,B;β=0f0)
    facts=Mantle.caps(dev); op=GemmOperation(C,A,B;β)
    # The default alone first: deriving the alternatives costs as much again.
    for alternatives in (false,true), spec in plan_specs(op,facts;alternatives)
        plan=build(spec,op)
        for splits in unique((splitsfor(plan,facts,op.M,op.N,op.K),1))
            choice=prepare_execution(plan,splits,dev,C,A,B;β)
            choice===nothing || return choice
        end
    end
    throw(ArgumentError("no derived GEMM plan runs this $(op.M)x$(op.N)x$(op.K) product on $(Mantle.devicename(dev))"))
end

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
    launch!(dev, gemm_launches(choice, C, A, B; α, β, bias, epi))
    return C
end

"""
    gemm_launches(choice, C, A, B; partials = nothing, α, β, bias, epi) -> Vector{KernelLaunch}

The launches of `choice` for `C = epi.(α * A * B + β * C .+ bias)`. A split product writes
the caller's `partials`, else fp32 planes it owns (`Mantle.splitscratch`): two programs
never share them.
"""
function gemm_launches(choice::ExecutionChoice, C, A, B; partials = nothing,
                       α = 1f0, β = 0f0, bias = nothing, epi = identity)
    recipe, splits = execution_recipe(choice), choice.splits
    splits == 1 && return [launch(recipe, C, A, B; α, β, bias, epi)]
    M, N = size(C)
    P = partials === nothing ? Mantle.splitscratch(C, M, N, splits) : partials
    return [launch(recipe, C, A, B; splits, partials = P),
            reduce_launch(C, P; α, β, bias, epi)]
end

function selectexecution(dev,C,A,B,M,N,K; α=1f0,β=0f0,bias=nothing,epi=identity,ranking=nothing)
    ranking === nothing || return rankedexecution(dev,C,A,B,ranking;β)
    if defaultoperation(α,β,bias,epi)
        measured = measuredchoice(dev,C,A,B)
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
