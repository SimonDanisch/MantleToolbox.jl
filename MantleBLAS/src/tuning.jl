"""
    tune(C, A, B; configs=nothing, rounds=5, target_seconds=0.01)

Measure legal configurations for this device, shape, input types and output type,
each unsplit and with its heuristic split count. Return `(ranking, seconds)`,
sorted fastest first, where `ranking` contains [`ExecutionChoice`](@ref) values.
Their `.config` and `.splits` describe the actual launches measured. Reuse with
`gemm!(C, A, B; ranking=result.ranking)`. Compilation is excluded from measurements.

Tuning writes to a separate output with the same strides as `C`; it preserves `C`,
`A`, and `B`. It measures the complete default operation (α=1, β=0, no epilogue),
including any split-K reduction. Matrix-vector tuning is not supported. It can
compile many kernels, so call it explicitly when a shape will be reused. `configs`
restricts the search to a supplied collection of configurations or explicit
execution choices. Legal guarded and exact candidates are both measured.
"""
function tune(C, A, B; configs=nothing, rounds::Int=5, target_seconds::Real=0.01)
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
    pool = tuningchoices(available, caps, M, N, K, eltype(A), eltype(B);
                         layouts, guarded_output=guardedoutput(output))
    isempty(pool) && throw(ArgumentError("no supplied GEMM configurations fit this operation"))
    trials = []
    for choice in pool
        cfg, splits = choice.config, choice.splits
        launches = if splits > 1
            P = partials(dev, M, N, splits)
            [launch(cfg, C, A, B; splits, partials=P), reduce_launch(C, P)]
        else
            [launch(cfg, C, A, B)]
        end
        # Both the GEMM and reduction put their output buffer first.
        lastlaunch = last(launches)
        launches[end] = ArrayLaunch(lastlaunch.kern,
            (storage, Base.tail(lastlaunch.args)...), lastlaunch.ndrange, lastlaunch.group)
        runlaunches!(dev, launches); KI.synchronize(dev)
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
    return (ranking=Tuple(pool[order]), seconds=measurements[order])
end

"Normalize and deduplicate the actual executions to measure, without fallback tiles."
function tuningchoices(available, caps, M, N, K, Ta, Tb;
                       layouts=(:r,:k), guarded_output=false)
    choices = ExecutionChoice[]
    for entry in available
        if entry isa ExecutionChoice
            executionlegal(entry, caps, M, N, K, Ta, Tb, guarded_output) && push!(choices, entry)
            continue
        end
        cfg = operandconfig(entry, caps, Ta, Tb, layouts)
        executionlegal(ExecutionChoice(cfg, 1), caps, M, N, K, Ta, Tb, false) || continue
        for splits in unique((splitsfor(cfg, caps, M, N, K), 1))
            c = splits == 1 && atomof(cfg) <: Cooperative && isexact(cfg) && guarded_output ?
                guardedconfig(cfg) : cfg
            choice = ExecutionChoice(c, splits)
            executionlegal(choice, caps, M, N, K, Ta, Tb, guarded_output) && push!(choices, choice)
        end
    end
    return unique(choices)
end

function tuningcandidates(caps, M, N, K, Ta, Tb, Tc; layouts=(:r,:k))
    # Measured starting points can use padding, tile order or pipelines that the
    # general search does not enumerate. Always measure the untuned choice too.
    base = tuningcandidates(caps, Ta, Tb)
    pushfirst!(base, choose(caps, M, N, K, Ta, Tb; Tc, layouts))
    return base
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
    prefetched = Config{Coop,4,4,2,2,1,(0,1),true,8,Int32,Pipeline{1,true,true}}
    fitsdevice(prefetched, caps, Ta) && legal(prefetched, Tb) && push!(base, prefetched)
    return base
end

function timedlaunches(dev, launches, n)
    start = time_ns()
    for _ in 1:n
        runlaunches!(dev, launches)
    end
    KI.synchronize(dev)
    return (time_ns() - start) * 1e-9 / n
end
