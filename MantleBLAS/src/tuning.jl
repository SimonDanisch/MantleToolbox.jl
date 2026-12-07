"""
    tune(C, A, B; configs=nothing, rounds=5, target_seconds=0.01, cache=false)

Measure legal configurations for this device, shape, input types and output type,
each unsplit and with its heuristic split count. Where supported, compare compiler
defaults with a maximum matching the actual workgroup. Return `(ranking, seconds)`,
sorted fastest first, where `ranking` contains [`ExecutionChoice`](@ref) values.
Their `.config`, `.splits` and `.workgroup_bound` describe the actual launches measured. Reuse with
`gemm!(C, A, B; ranking=result.ranking)`. Compilation is excluded from measurements.

Tuning writes to a separate output with the same strides as `C`; it preserves `C`,
`A`, and `B`. It measures the complete default operation (α=1, β=0, no epilogue),
including any split-K reduction. Matrix-vector tuning is not supported. It can
compile many kernels, so call it explicitly when a shape will be reused. The default
search includes the reference plans for half-precision inputs. `configs` restricts the
search to a supplied collection of configurations, GemmPlans or explicit execution
choices. Plans are preserved unchanged and tested against the actual operation and
backend capabilities; like configurations, a bare plan is measured with and without a
compiler bound and split. Legal guarded and exact candidates are both measured.

With `cache=true`, install the winner for ordinary `gemm!` calls on the same
device, shape, types, strides, offsets and alignment class. It applies only to
the measured default operation; explicit rankings take precedence. No ordinary
call benchmarks implicitly. Use [`clear_tuning!`](@ref) to discard installed choices.
"""
function tune(C, A, B; configs=nothing, rounds::Int=5, target_seconds::Real=0.01, cache::Bool=false)
    M, N, K = checkdims(C, A, B)
    M > 0 && N > 1 && K > 0 || throw(ArgumentError("tuning requires M,K > 0 and N > 1"))
    rounds > 0 && target_seconds > 0 || throw(ArgumentError("timing limits must be positive"))
    output = gemmstrides(C)
    c = output[1]
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(c))
    caps = Mantle.caps(dev)
    # Keep C's layout (including transpose/views) without touching its parent.
    # The kernel accepts the storage and strides directly, so replace only storage.
    storage = KI.allocate(dev, eltype(C), size(c))
    layouts = inputlayouts(A, B)
    available = configs === nothing ?
        tuningcandidates(caps, M, N, K, eltype(A), eltype(B), eltype(C); layouts) : collect(configs)
    pool = operation_tuningchoices(available,dev,C,A,B,M,N,K)
    isempty(pool) && throw(ArgumentError("no supplied GEMM configurations fit this operation"))
    trials = []
    for choice in pool
        cfg, splits = execution_recipe(choice), choice.splits
        launches = if splits > 1
            P = partials(dev, M, N, splits)
            [launch(cfg, C, A, B; splits, partials=P, workgroup_bound=choice.workgroup_bound), reduce_launch(C, P)]
        else
            [launch(cfg, C, A, B; workgroup_bound=choice.workgroup_bound)]
        end
        # Both the GEMM and reduction put their output buffer first.
        lastlaunch = last(launches)
        launches[end] = KernelLaunch(lastlaunch.kern,
            (storage, Base.tail(lastlaunch.args)...), lastlaunch.ndrange, lastlaunch.group;
            workgroup_bound=lastlaunch.workgroup_bound)
        launch!(dev, launches); KI.synchronize(dev)
        push!(trials, launches)
    end
    # Compile the whole search first. Interleaving compilation with measurement
    # repeatedly lets GPU clocks fall, which can select a slower configuration.
    warm_start = time_ns()
    while (time_ns() - warm_start) * 1e-9 < 0.25
        timedlaunches(dev, first(trials), 4)
    end
    repeats = [clamp(ceil(Int, target_seconds / max(timedlaunches(dev, l, 2), 1e-9)), 2, 1024) for l in trials]
    samples = Matrix{Float64}(undef, rounds, length(trials))
    # Reverse the order on alternate rounds to distribute clock/thermal drift.
    for r in 1:rounds, i in (isodd(r) ? eachindex(trials) : reverse(eachindex(trials)))
        samples[r, i] = timedlaunches(dev, trials[i], repeats[i])
    end
    measurements = [sort!(samples[:, i])[cld(rounds, 2)] for i in eachindex(trials)]
    order = sortperm(measurements)
    cache && installchoice!(dev,C,A,B,M,N,K,pool[first(order)])
    return (ranking=Tuple(pool[order]), seconds=measurements[order])
end

"Normalize and deduplicate the actual executions to measure, without fallback tiles."
function tuningchoices(available, caps, M, N, K, Ta, Tb;
                       layouts=(:r,:k), guarded_output=false, workgroup_bound_supported=false)
    choices = ExecutionChoice[]
    for entry in available
        if entry isa ExecutionChoice
            executionlegal(entry, caps, M, N, K, Ta, Tb, guarded_output;
                           workgroup_bound_supported) && push!(choices, entry)
            continue
        end
        cfg = operandconfig(entry, caps, Ta, Tb, layouts)
        executionlegal(ExecutionChoice(cfg, 1), caps, M, N, K, Ta, Tb, false) || continue
        for splits in unique((splitsfor(cfg, caps, M, N, K), 1))
            c = splits == 1 && atomof(cfg) <: Cooperative && isexact(cfg) && guarded_output ?
                guardedconfig(cfg) : cfg
            for bound in (workgroup_bound_supported ? (nothing, wgsize(c)) : (nothing,))
                choice = ExecutionChoice(c, splits; workgroup_bound=bound)
                executionlegal(choice, caps, M, N, K, Ta, Tb, guarded_output;
                               workgroup_bound_supported) && push!(choices, choice)
            end
        end
    end
    return unique(choices)
end

function tuningcandidates(caps, M, N, K, Ta, Tb, Tc; layouts=(:r,:k))
    # Measured starting points can use padding, tile order or pipelines that the
    # general search does not enumerate. Always measure the untuned choice too.
    base = tuningcandidates(caps, Ta, Tb)
    pushfirst!(base, choose(caps, M, N, K, Ta, Tb; Tc, layouts))
    append!(base, flexiblecandidates(caps, M, N, K, Ta, Tb))
    # Reference plans need mapped matrix memory and a compiler phase boundary;
    # operation_tuningchoices keeps only those the device and operation prove.
    Ta === Tb === Float16 && supported(Coop, caps, Ta, Tb) || return base
    return vcat(base, reference_candidates())
end

# Tile order and K stagger change the reference recipes by 3-7% on gfx1151 at
# 2048-4096 (group 1 or 2 ahead of the recipes' 8), so all of them are measured.
reference_candidates() = [reference_plan(; depth, buffers, group, stagger)
    for (depth, buffers, staggers) in ((16, 1, (0,)), (32, 1, (0, 32)), (32, 2, (0,)))
    for group in (1, 2, 4, 8) for stagger in staggers]

# Flexible matrix dimensions (VK_NV_cooperative_matrix2) make every multiple of the
# granularity up to its maximum legal; tiling each of 27 such shapes like a table shape
# gave 7281 tuning choices at 1024^3 on an RTX 3070 Laptop, aborted after 80 minutes.
# Here one instruction per subgroup covers that subgroup's whole output tile, and the
# search is the block tiles a vendor library uses on such devices: at most
# length(tiles) * length(depths) * length(policies) configurations for any range.
# `tiles` (rows, columns, subgroups along rows, along columns) are the block tiles that
# cuBLASLt 13.8 ranked first for 107 of 108 fp16 products with fp32 accumulation
# (256 to 8192 per dimension, RTX 3070 Laptop), with CUTLASS's subgroup arrangements;
# subgroup tiles stay within 64x64 (128 fp32 accumulators per lane). cuBLAS's K blocks
# are 32 and 64 deep; 16 fits two shared buffers of the larger tiles in 48 KB. The
# policies overlap the next block's loads with the multiply through registers or a
# second shared buffer; without either, 256x128 and 128x256 ran 10-20% slower at 1024^3.
function flexiblecandidates(caps, M, N, K, ::Type{Ta}, ::Type{Tb};
        tiles=((256,128,4,2), (128,256,2,4), (128,128,2,2), (128,64,2,2), (64,128,2,2), (64,64,2,2)),
        depths=(16,32,64), policies=(Pipeline{1,true,true}, Pipeline{2,true,false})) where {Ta,Tb}
    found = []
    for (BM, BN, WM, WN) in tiles
        AT = flexibleatom(caps, BM ÷ WM, BN ÷ WN, Ta)
        AT === nothing && continue
        for BK in depths, policy in policies
            BK % atom_k(AT) == 0 || continue
            # Skip blocks padding any dimension by half a block or more.
            any(((E, B),) -> 2 * (cld(E, B) * B - E) >= B, ((M, BM), (N, BN), (K, BK))) && continue
            c = Config{AT,1,1,WM,WN,BK ÷ atom_k(AT),(1,1),true,8,Int32,policy}
            M % BM == N % BN == K % BK == 0 || (c = guardedconfig(c))
            fitsdevice(c, caps, Ta) && legal(c, Tb) && !(c in found) && push!(found, c)
        end
    end
    return found
end

"The subgroup instruction of an `m x n` output tile from a flexible-dimension range, if any."
function flexibleatom(caps, m, n, ::Type{T}) where {T}
    for r in caps.shape_ranges
        s = Mantle.MatrixShape(T, Float32, m, n, r.granularity.K, Mantle.SubgroupScope())
        Mantle.supports(r, s) && return Cooperative{m,n,s.K}
    end
    return nothing
end

function tuningcandidates(caps, Ta, Tb)
    base = candidates(caps, Ta, Tb)
    buffered = [Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,p.PAD,true,p.G,p.I,2}
                for c in base if isexact(c) for p in (params(c),)]
    # Keep padding in bytes constant while testing vector width and scheduling.
    packed = [Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,pad,true,p.G,p.I,policy}
              for c in base if isexact(c) && atomof(c) <: Cooperative
              for p in (params(c),)
              for pad in ((p.PAD[1] * sizeof(smemtype(c)) ÷ 16,
                           p.PAD[2] * sizeof(smemtype(c)) ÷ 16),)
              for policy in (Pipeline{1,true,false}, Pipeline{1,true,true}, Pipeline{2,true,false})]
    append!(base, filter(c -> fitsdevice(c, caps, Ta) && legal(c, Tb), buffered))
    append!(base, filter(c -> fitsdevice(c, caps, Ta) && legal(c, Tb), packed))
    # A measured 128x128x16 prefetched tile uses no A padding. The general
    # packed sweep preserves its scalar tiles' padding and cannot discover it.
    # G=2 improved large native products by changing operand reuse across tiles;
    # retain G=8 too, since the traversal winner depends on the operation.
    for G in (8,2)
        prefetched = Config{Coop,4,4,2,2,1,(0,1),true,G,Int32,Pipeline{1,true,true}}
        fitsdevice(prefetched, caps, Ta) && legal(prefetched, Tb) && push!(base, prefetched)
    end
    return base
end

function timedlaunches(dev, launches, n)
    start = time_ns()
    for _ in 1:n
        launch!(dev, launches)
    end
    KI.synchronize(dev)
    return (time_ns() - start) * 1e-9 / n
end
