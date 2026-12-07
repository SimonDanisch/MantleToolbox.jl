"""
    tune(C, A, B; configs=nothing, rounds=24, finalists=6, target_seconds=0.01, rest_seconds=5,
         cache=false)

Measure legal configurations for this device, shape, input types and output type,
each unsplit and with its heuristic split count. Where supported, compare compiler
defaults with a maximum matching the actual workgroup. Return `(ranking, seconds)`
with [`ExecutionChoice`](@ref) values in `ranking`: the pick first, then the others
sorted by their estimated seconds per product.
Their `.config`, `.splits` and `.workgroup_bound` describe the actual launches measured. Reuse with
`gemm!(C, A, B; ranking=result.ranking)`. Compilation is excluded from measurements.

GPU clocks drift during a long search (power limits, temperature) by more than the
leading candidates differ, so every timing is relative to a reference timed next to
it: the choice `gemm!` makes without tuning, which the default search always
measures, or else the first supplied candidate. Each group of candidates is timed
between two reference samples, about `target_seconds` per sample, and each sample
follows an untimed one of the same candidate, since the clock right after a switch
still reflects the previous kernel. A screen times every candidate once. If it took
longer than `rest_seconds`, the device then idles that long, so that the `finalists`
fastest run at the clocks of a short workload, as a rested benchmark times them, rather
than at the sustained power limit a long screen reaches on some devices, where
near-equal kernels can swap places; `rest_seconds=0` measures them in the state the
screen left. They run `rounds` rounds, in orders where each follows every other one
equally often, and each is estimated by its median ratio to the reference. The pick is
the fastest finalist, except that the untuned choice is kept unless a finalist beats it
by more than three standard errors of that median, estimated from the spread of its
ratios.

Tuning writes to a separate output with the same strides as `C`; it preserves `C`,
`A`, and `B`. It measures the complete default operation (α=1, β=0, no epilogue),
including any split-K reduction. Matrix-vector tuning is not supported. It can
compile many kernels, so call it explicitly when a shape will be reused. The default
search includes the reference plans for half-precision inputs. `configs` restricts the
search to a supplied collection of configurations, GemmPlans or explicit execution
choices. Plans are preserved unchanged and tested against the actual operation and
backend capabilities; like configurations, a bare plan is measured with and without a
compiler bound and split. Legal guarded and exact candidates are both measured.

With `cache=true`, install the pick for ordinary `gemm!` calls on the same
device, shape, types, strides, offsets and alignment class. It applies only to
the measured default operation; explicit rankings take precedence. No ordinary
call benchmarks implicitly. Use [`clear_tuning!`](@ref) to discard installed choices.
"""
function tune(C, A, B; configs=nothing, rounds::Int=24, finalists::Int=6, target_seconds::Real=0.01,
              rest_seconds::Real=5, cache::Bool=false)
    M, N, K = checkdims(C, A, B)
    M > 0 && N > 1 && K > 0 || throw(ArgumentError("tuning requires M,K > 0 and N > 1"))
    rounds > 0 && finalists > 0 && target_seconds > 0 && rest_seconds >= 0 ||
        throw(ArgumentError("timing limits must be positive"))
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
    untuned = defaultexecution(dev,C,A,B,M,N,K)
    configs === nothing && !(untuned in pool) && pushfirst!(pool, untuned)
    isempty(pool) && throw(ArgumentError("no supplied GEMM configurations fit this operation"))
    # Compile the whole search first. Interleaving compilation with measurement
    # repeatedly lets GPU clocks fall, which can select a slower configuration.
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
        # Compiles the kernels and the host code that times them; the latter would
        # otherwise land in the candidate's first sample.
        timedlaunches(dev, launches, 1)
        push!(trials, launches)
    end
    reference = something(findfirst(==(untuned), pool), 1)
    measured = rankmeasured((i, n) -> timedlaunches(dev, trials[i], n), length(trials), reference;
                            prefer_reference=pool[reference] == untuned, rounds, finalists, target_seconds,
                            rest_seconds)
    cache && installchoice!(dev,C,A,B,M,N,K,pool[first(measured.order)])
    return (ranking=Tuple(pool[measured.order]), seconds=measured.seconds)
end

# Absolute times of a long sequential search are not comparable. On a gfx1151 APU the
# package power limit fell from 71 W to 60 W about 8 s into the former loop over 484
# candidates at 1024^3 (five rounds in alternating order, median per candidate), and
# the clock wandered between 2130 and 2400 MHz. Each candidate's five samples fell at
# times fixed by its pool position: the plans at the end of the pool took their median
# from the 60 W phase, the Configs in the middle from the 71 W phase, and a Config
# 4% slower than the untuned plan under rested timing ranked first. Timed side by side
# for half a second, the same leaders kept their rested order whether the GPU had
# rested for 5 s or run for 20 s, so only ratios of samples taken close together in
# time are compared here. The clock also depends on the kernel that ran just before: at
# 4096^3 (three runs per sample) a plan ran 1.9% faster after a slow Config than after
# the untuned plan and 1.7% slower after another plan, even with one untimed run of its
# own in between, and rotating the order gave each finalist the same two or three
# predecessors, enough to pick a plan 0.3% slower under rested timing. At 3072^3 the
# K16 plan measured 1.1-1.8% ahead of the untuned plan right after each switch and
# 0.1-0.7% behind it after an untimed batch of its own as long as the sample, like rested
# timing (0.2% behind), which measures each kernel in steady state. So every timed batch
# follows such a lead-in, and the finalists also take turns in balanced orders. Even so,
# right after the 20 s screen at 3072^3 (sustained 60 W limit, reference at 27.4 TF) the
# K16 plan was 0.9-1.2% ahead and was picked once in four tunes; after 5 s of rest
# (reference at 31.0 TF, the rested level) it was 0.3% ahead to 0.1% behind and never
# picked. Detecting the limit from the screen's reference samples missed tunes that
# started at it after earlier work, so every screen longer than the rest is followed
# by one.
#
# With six finalists as fast as the reference and 0.5% Gaussian noise per sample,
# accepting at two standard errors after 12 rounds picked another finalist in 29% of
# simulated tunes; three standard errors after 24 rounds did in 3.5%, and still picked
# one 1% faster in 98.5%.
"""
    rankmeasured(sample, count, reference; prefer_reference, rounds, finalists, target_seconds,
                 rest_seconds, group=8, warm_seconds=0.25, z=3)

Rank candidates `1:count` from `sample(i, n)`, seconds per run of candidate `i` over a
batch of `n` runs. Returns `(order, seconds)`: candidate indices, the pick first and the
rest by estimate, and their estimated seconds per run on the scale of the reference's
samples. After `warm_seconds` on the reference, every timed batch follows an untimed
batch of the same candidate and size. Every sample of another candidate is taken
between two reference samples and divided by the reference interpolated to its
position, which cancels drift linear in time. The screen times each candidate once, in
groups of `group`. If the device has measured more than `rest_seconds` of work by then,
it idles `rest_seconds` and warms up again. The `finalists` fastest then run `rounds`
rounds in the orders of [`balancedorders`](@ref), so that each follows every other one
equally often (exactly, when `rounds` is a multiple of the cycle), each estimated by
its median ratio. With `prefer_reference`, another finalist is picked only if its
median log ratio is below zero by more than `z` standard errors,
`1.2533 * 1.4826 * MAD / sqrt(rounds)`.
"""
function rankmeasured(sample, count::Int, reference::Int; prefer_reference::Bool, rounds::Int,
                      finalists::Int, target_seconds::Real, rest_seconds::Real, group::Int=8,
                      warm_seconds::Real=0.25, z::Real=3)
    1 <= reference <= count || throw(ArgumentError("reference must be a candidate"))
    # Measured device time so far.
    worked = Ref(0.0)
    timed = (i, n) -> (t = sample(i, n); worked[] += n * t; t)
    warm(timed, reference, warm_seconds)
    # Batches of about target_seconds keep the synchronization in each sample a similar
    # small fraction for all candidates, and positions proportional to time.
    runs = [clamp(ceil(Int, target_seconds / max(timed(i, 2), 1e-9)), 1, 1024) for i in 1:count]
    references = [steadysample(timed, reference, runs[reference])]
    relative = ones(count)
    for members in Iterators.partition([i for i in 1:count if i != reference], group)
        relative[members] .= bracketed(timed, runs, members, reference, references)
    end
    final = sort!([i for i in 1:count if i != reference]; by=i -> relative[i])[1:min(finalists, count - 1)]
    if rest_seconds > 0 && worked[] > rest_seconds
        sleep(rest_seconds)
        warm(timed, reference, warm_seconds)
        push!(references, steadysample(timed, reference, runs[reference]))
    end
    ratios = Matrix{Float64}(undef, rounds, length(final))
    orders = balancedorders(length(final))
    for r in 1:rounds
        order = orders[mod1(r, length(orders))]
        ratios[r, order] .= log.(bracketed(timed, runs, final[order], reference, references))
    end
    shifts = [medianof(ratios[:, j]) for j in eachindex(final)]
    errors = [1.2533 * 1.4826 * medianof(abs.(ratios[:, j] .- shifts[j])) / sqrt(rounds) for j in eachindex(final)]
    scale = medianof(references)
    seconds = relative .* scale
    seconds[final] .= exp.(shifts) .* scale
    better = [final[j] for j in eachindex(final) if !prefer_reference || shifts[j] < -z * errors[j]]
    pick = isempty(better) ? reference : argmin(i -> seconds[i], better)
    # The reference wins ties when no finalist has to beat it.
    seconds[pick] < seconds[reference] || (pick = reference)
    order = [pick; sort!([i for i in 1:count if i != pick]; by=i -> seconds[i])]
    return (order=order, seconds=seconds[order])
end

"""Orders of `1:n` in which, over a cycle, each item comes first equally often and directly
follows every other item equally often (a Williams design). A cycle is `n` orders for even
`n` and `2n` for odd `n`."""
function balancedorders(n)
    start = [isodd(j) ? (j + 1) ÷ 2 : mod(-(j ÷ 2), n) for j in 0:n-1]
    orders = [mod.(start .+ i, n) .+ 1 for i in 0:n-1]
    isodd(n) && append!(orders, reverse.(orders))
    return isempty(orders) ? [Int[]] : orders
end

"Run `reference` for `seconds`, so that an idle device raises its clocks."
function warm(sample, reference, seconds)
    started = time_ns()
    while (time_ns() - started) * 1e-9 < seconds
        sample(reference, 4)
    end
end

"A timed batch of `n` runs of candidate `i` after an untimed one, in steady state."
steadysample(sample, i, n) = (sample(i, n); sample(i, n))

"Time `members` after the last reference sample, then the reference again (appended to
`references`); each member's time relative to the reference interpolated to its place."
function bracketed(sample, runs, members, reference, references)
    times = [steadysample(sample, i, runs[i]) for i in members]
    before = last(references)
    after = steadysample(sample, reference, runs[reference])
    push!(references, after)
    places = length(members) + 1
    return [t / (before + (after - before) * p / places) for (p, t) in enumerate(times)]
end

medianof(x) = (s = sort(x); n = length(s); isodd(n) ? s[cld(n, 2)] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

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
    append!(base, ringcandidates(caps, M, N, K, Ta, Tb))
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

# Rings of shared buffers lowered from the pipeline schedule (`reference_pipeline_schedule`:
# tile t copies tile t+N-1) for the block tiles cuBLAS runs with three stages on an RTX
# 3070 Laptop GPU, 256x128x32 and 128x128x32, and the 64x64 tile the tuner picks at
# 1024^3, with the subgroup tiles of `flexiblecandidates`. cuBLAS's 72 KB rings do not
# fit a 48 KB workgroup: 256x128 fits three stages at K 16, 128x128x32 three only without
# row padding (3 x 16 KB), 64x64 four at K 32. Two buffers are the solution-71 cadence,
# not the two-buffer loop of `Pipeline{2,true,false}`. At most length(tiles) *
# length(depths) * length(stages) configurations, exact ones only: the guarded edge
# staging has one buffer.
# Tuned with two stages only: three and four measured slower than two at every shape on
# the RTX 3070 Laptop GPU through Vulkan, where without asynchronous copies more buffers
# hide no latency and the shared-memory-to-matrix path is the limit. Deeper rings stay
# available through `stages`.
function ringcandidates(caps, M, N, K, ::Type{Ta}, ::Type{Tb};
        tiles=((256,128,4,2), (128,128,2,2), (64,64,2,2)), depths=(16,32,64), stages=(2,)) where {Ta,Tb}
    found = []
    for (BM, BN, WM, WN) in tiles
        AT = flexibleatom(caps, BM ÷ WM, BN ÷ WN, Ta)
        AT === nothing && continue
        for BK in depths, n in stages
            BK % atom_k(AT) == 0 && M % BM == N % BN == K % BK == 0 || continue
            # Padded shared rows where they fit, else unpadded ones.
            for pad in ((1,1), (0,0))
                c = Config{AT,1,1,WM,WN,BK ÷ atom_k(AT),pad,true,8,Int32,Pipeline{n,true,true}}
                fitsdevice(c, caps, Ta) && legal(c, Tb) || continue
                c in found || push!(found, c)
                break
            end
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
