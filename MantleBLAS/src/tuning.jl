"""
    tune(C, A, B; configs=nothing, rounds=24, finalists=6, target_seconds=0.01, rest_seconds=5,
         cache=false, verbose=true)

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
still reflects the previous kernel. Some devices also run every kernel several times
slower, by a factor that differs per kernel, for a while after idling or under
sustained load, so a group counts only if its two reference samples agree with each
other and with the reference's typical time; otherwise the reference is timed until it
has settled there and the group is timed again. Measurement starts once the reference
has settled. A screen times every candidate once; the `finalists` fastest are then
timed again in fresh groups until each has two agreeing ratios (or three). From then on
each sample follows a lead-in of about 0.1 s of its own kernel, since right after a switch
some devices run a kernel up to 15% faster or slower than in a run of its own. Whenever
the device has worked longer than `rest_seconds` since the last rest, it idles that
long before the next final round, so that the finalists run at the clocks of a short
workload, as a rested benchmark times them, rather than at the sustained power limit a
long measurement reaches on some devices, where near-equal kernels can swap places;
`rest_seconds=0` measures them in the state the screen left. They run `rounds` rounds,
in orders where each follows every other one equally often, and each is estimated by
its median ratio to the reference. The pick is
the fastest finalist, except that the untuned choice is kept unless a finalist beats it
by more than three standard errors of that median, estimated from the spread of its
ratios.

Tuning writes to a separate output with the same strides as `C`; it preserves `C`,
`A`, and `B`. It measures the complete default operation (α=1, β=0, no epilogue),
including any split-K reduction. Matrix-vector tuning is not supported. It can
compile many kernels, so call it explicitly when a shape will be reused; with `verbose`,
it prints a line per candidate compiled. The default search includes the reference plans
for half-precision inputs, and leaves out guarded tiles whose blocks divide the problem:
their exact twins compute the same without the edge code. `configs` restricts the
search to a supplied collection of configurations, GemmPlans or explicit execution
choices. Plans are preserved unchanged and tested against the actual operation and
backend capabilities; like configurations, a bare plan is measured with and without a
compiler bound and split. Legal guarded and exact supplied candidates are both measured.

With `cache=true`, install the pick for ordinary `gemm!` calls on the same
device, shape, types, strides, offsets and alignment class. It applies only to
the measured default operation; explicit rankings take precedence. No ordinary
call benchmarks implicitly. Use [`clear_tuning!`](@ref) to discard installed choices.
"""
function tune(C, A, B; configs=nothing, rounds::Int=24, finalists::Int=6, target_seconds::Real=0.01,
              rest_seconds::Real=5, cache::Bool=false, verbose::Bool=true)
    M, N, K = checkdims(C, A, B)
    M > 0 && N > 1 && K > 0 || throw(ArgumentError("tuning requires M,K > 0 and N > 1"))
    rounds > 0 && finalists > 0 && target_seconds > 0 && rest_seconds >= 0 ||
        throw(ArgumentError("timing limits must be positive"))
    output = gemmstrides(C)
    c = output[1]
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(c))
    # Keep C's layout (including transpose/views) without touching its parent.
    # The kernel accepts the storage and strides directly, so replace only storage.
    storage = KI.allocate(dev, eltype(C), size(c))
    pool, untuned = tuningpool(dev, C, A, B, M, N, K; configs)
    # Compile the whole search first. Interleaving compilation with measurement
    # repeatedly lets GPU clocks fall, which can select a slower configuration.
    trials = []
    # Every timing waits for its trial's launches before the next trial runs, so the
    # trials of one split count share partials for the duration of the search.
    partials = Dict{Int,Any}()
    start = time()
    for (n, choice) in enumerate(pool)
        compiling = time()
        splits = choice.splits
        P = splits == 1 ? nothing : get!(() -> Mantle.splitscratch(C, M, N, splits), partials, splits)
        launches = gemm_launches(choice, C, A, B; partials = P)
        # Both the GEMM and reduction put their output buffer first.
        lastlaunch = last(launches)
        launches[end] = KernelLaunch(lastlaunch.kern,
            (storage, Base.tail(lastlaunch.args)...), lastlaunch.ndrange, lastlaunch.group;
            workgroup_bound=lastlaunch.workgroup_bound)
        # Compiles the kernels and the host code that times them; the latter would
        # otherwise land in the candidate's first sample.
        timedlaunches(dev, launches, 1)
        push!(trials, launches)
        verbose && println("tune: compiled candidate ", n, "/", length(pool), " in ", round(time() - compiling; digits=1),
                           " s, ", round(time() - start; digits=1), " s elapsed")
    end
    reference = something(findfirst(==(untuned), pool), 1)
    measured = rankmeasured((i, n) -> timedlaunches(dev, trials[i], n), length(trials), reference;
                            prefer_reference=pool[reference] == untuned, rounds, finalists, target_seconds,
                            rest_seconds)
    cache && installchoice!(dev,C,A,B,M,N,K,pool[first(measured.order)])
    return (ranking=Tuple(pool[measured.order]), seconds=measured.seconds)
end

"""
    tuningpool(dev, C, A, B, M, N, K; configs=nothing) -> (pool, untuned)

The executions [`tune`](@ref) measures and the untuned choice: the legal ones of `configs`,
or the default search's candidates for this operation, the untuned choice among them.
"""
function tuningpool(dev, C, A, B, M, N, K; configs=nothing)
    available = configs === nothing ?
        tuningcandidates(Mantle.caps(dev), M, N, K, eltype(A), eltype(B), eltype(C); layouts=inputlayouts(A, B)) :
        collect(configs)
    pool = operation_tuningchoices(available,dev,C,A,B,M,N,K)
    untuned = defaultexecution(dev,C,A,B,M,N,K)
    configs === nothing && !(untuned in pool) && pushfirst!(pool, untuned)
    isempty(pool) && throw(ArgumentError("no supplied GEMM configurations fit this operation"))
    return pool, untuned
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
# A ratio is only as good as the clock state its kernels shared, and some devices change
# that state for one kernel and not another. On an RTX 3070 Laptop GPU through Vulkan
# (driver 621.47, 140 W limit) every dispatch ran 3-20x slower for up to a second after the
# device idled, past the former fixed 0.25 s warm-up, and under sustained load the untuned
# choice alone ran 20-50x slower for 1-3 s while the candidates timed between its samples
# ran at their usual speed (at 1024^3 2.4, then 1.6 and 1.0 ms per run instead of 0.12 ms;
# at 4096^3 238 down to 41 ms instead of 4.8 ms). Interpolating every bracket, the former
# screen ranked 49, 24 and 25 candidates at 1024^3, 1024x1024x4096 and 4096^3 at 250-600 TF
# (cuBLAS reaches 26-34 TF there), all from brackets around such reference samples; they
# filled the finalists and the untuned choice was kept although faster ones existed. So a
# bracket counts only if its two reference samples agree and lie within `slowdown` of the
# reference's typical time, the median over counted brackets, which a minority of slow
# brackets cannot set; brackets counted before it was known are checked against the
# screen's final median. The slow reference samples there were 8-50x above it, the ends
# of slow starts 2.4x, while the reference's drift stayed far inside (the 71 W to 60 W
# step on gfx1151 is 13%). The two reference samples of a bracket differed by up to 4% on
# gfx1151 and by a median of 2-6% and up to 22% on the RTX 3070 Laptop GPU, so the limit
# for their agreement follows their measured spread. On that GPU the untuned choice also
# ran 10% slower in a run of its own samples than right after other kernels (4.8 against
# 4.2-4.5 ms at 4096^3): the reference sample a settle ends with does not compare with the
# one closing a bracket, so the bracket after a settle only provides a sample that follows
# candidates. Without it every settle failed the next bracket, which settled again. The
# fastest screen ratios decide which candidates reach the final, so each finalist needs a
# second ratio from fresh brackets that agrees with its first, or a third whose median
# counts.
#
# Right after a switch, kernels on that GPU also ran up to 15% faster or slower than in a
# run of their own, for 50-100 ms and depending on the pair. Alternating with a 32x32
# tile at 1024x1024x4096, the untuned choice took 0.39-0.43 ms per run after a lead-in of
# one 10 ms batch and 0.36-0.39 ms after 0.1 s, so a 32x32 tile 6-8% slower than it in
# a run of its own measured 12-14% faster, ahead of a 64x64 tile 11% faster. A 0.1 s
# lead-in reproduced the ratios of 0.1 s batches and of continuous runs, three 10 ms
# batches or 0.03 s did not, 0.05 s halfway. The screen keeps one batch, its ratios only
# choose whom to confirm; confirmations and the final take the long lead-in, and with it
# ten times longer rounds, so the final rests whenever it has worked `rest_seconds`.
#
# With six finalists as fast as the reference and 0.5% Gaussian noise per sample,
# accepting at two standard errors after 12 rounds picked another finalist in 29% of
# simulated tunes; three standard errors after 24 rounds did in 3.5%, and still picked
# one 1% faster in 98.5%.
"""
    rankmeasured(sample, count, reference; prefer_reference, rounds, finalists, target_seconds,
                 rest_seconds, group=8, z=3, tolerance=0.05, slowdown=1.5, settle_seconds=2,
                 window=3, attempts=3, lead_seconds=0.1)

Rank candidates `1:count` from `sample(i, n)`, seconds per run of candidate `i` over a
batch of `n` runs. Returns `(order, seconds)`: candidate indices, the pick first and the
rest by estimate, and their estimated seconds per run on the scale of the reference's
samples. Every timed batch follows an untimed lead-in of the same candidate: one batch
of the same size in the screen, about `lead_seconds` from then on. Every sample of
another candidate is taken in a bracket between two reference samples and divided by
the reference interpolated to its position, which cancels drift linear in time.

A bracket counts if its two reference samples agree, within `tolerance` (relative) or,
after eight brackets, four robust standard deviations of the brackets' changes if that is
more, and their mean is at most `slowdown` times the reference's typical time, the median
over the brackets counted so far. A bracket whose reference samples only disagree is
measured again right away, one whose reference ran slower once the reference has settled;
the last of `attempts` counts regardless. The reference has settled when `window`
consecutive samples agree and, once a typical time is known, their median lies within
`slowdown` of it. It also settles before the screen and after every rest. A settle
that has not succeeded after `settle_seconds` of measured time idles `rest_seconds` and
starts again, `attempts` times at most (once before the screen, since idling cannot help
a merely noisy device). The bracket after a settle does not count: it provides a reference
sample that follows candidates, as the one closing the next bracket will.

The screen times each candidate once, in groups of `group`. Brackets whose reference was
slower than `slowdown` times the final typical time are measured again, at most
`attempts` times. Each of the `finalists` fastest is then measured again in fresh
brackets until two of its ratios agree as two reference samples must, or it has three,
and its median ratio counts; a candidate falling out of the fastest is replaced by the
next. The finalists run `rounds` rounds in the orders of [`balancedorders`](@ref), so
that each follows every other one equally often (exactly, when `rounds` is a multiple
of the cycle), each estimated by its median ratio. Before a round, a device that has
measured more than `rest_seconds` of work since the start or its last rest idles
`rest_seconds`. With `prefer_reference`, another finalist is picked only if its median
log ratio is below zero by more than `z` standard errors,
`1.2533 * 1.4826 * MAD / sqrt(rounds)`.
"""
function rankmeasured(sample, count::Int, reference::Int; prefer_reference::Bool, rounds::Int,
                      finalists::Int, target_seconds::Real, rest_seconds::Real, group::Int=8, z::Real=3,
                      tolerance::Real=0.05, slowdown::Real=1.5, settle_seconds::Real=2, window::Int=3,
                      attempts::Int=3, lead_seconds::Real=0.1)
    1 <= reference <= count || throw(ArgumentError("reference must be a candidate"))
    group > 0 && tolerance > 0 && slowdown > 1 + tolerance && settle_seconds >= 0 && window > 1 && attempts > 0 &&
        lead_seconds >= 0 || throw(ArgumentError("invalid bracket limits"))
    t = RatioTiming{typeof(sample)}(sample, reference, ones(Int, count), target_seconds, rest_seconds, tolerance,
                                    slowdown, settle_seconds, window, attempts, 0.0, 1, 0.0, NaN, false,
                                    Float64[], Float64[])
    # Batches of about target_seconds keep the synchronization in each sample a similar
    # small fraction for all candidates, and positions proportional to time.
    t.runs[reference] = runsfor(t, measure!(t, reference, 2))
    settle!(t, nothing)
    count == 1 && return (order=[reference], seconds=[t.before])
    others = [i for i in 1:count if i != reference]
    for i in others
        t.runs[i] = runsfor(t, measure!(t, i, 2))
    end
    t.before = steadysample!(t, reference)
    t.chained = true
    # Log ratios of each candidate, and the reference level of its screen bracket.
    ratios = [Float64[] for _ in 1:count]
    levels = zeros(count)
    pending = others
    for pass in 1:attempts
        isempty(pending) && break
        pass > 1 && settle!(t, typical(t))
        for members in Iterators.partition(pending, group)
            r, level = counted!(t, members)
            for (i, x) in zip(members, r)
                ratios[i] = [log(x)]
                levels[i] = level
            end
        end
        # Brackets counted before the typical time was known can lie in a slow phase.
        pending = [i for i in others if levels[i] > t.slowdown * typical(t)]
    end
    estimate(i) = i == reference ? 0.0 : medianof(ratios[i])
    agreed(x) = length(x) > 2 || length(x) == 2 && abs(x[1] - x[2]) <= log1p(limit(t))
    F = min(finalists, count - 1)
    final = sort(others; by=estimate)[1:F]
    # From here on samples follow long lead-ins; the next bracket primes with them.
    t.lead = max(1, round(Int, lead_seconds / target_seconds))
    t.chained = false
    while !all(i -> agreed(ratios[i]), final)
        # Fresh brackets, other neighbours and places.
        for members in Iterators.partition(reverse(filter(i -> !agreed(ratios[i]), final)), group)
            r, _ = counted!(t, members)
            for (i, x) in zip(members, r)
                push!(ratios[i], log(x))
            end
        end
        final = sort(others; by=estimate)[1:F]
    end
    finals = Matrix{Float64}(undef, rounds, F)
    orders = balancedorders(F)
    for r in 1:rounds
        rested!(t)
        order = orders[mod1(r, length(orders))]
        finals[r, order] .= log.(first(counted!(t, final[order])))
    end
    shifts = [medianof(finals[:, j]) for j in 1:F]
    errors = [1.2533 * 1.4826 * medianof(abs.(finals[:, j] .- shifts[j])) / sqrt(rounds) for j in 1:F]
    scale = typical(t)
    seconds = [exp(estimate(i)) * scale for i in 1:count]
    seconds[final] .= exp.(shifts) .* scale
    better = [final[j] for j in 1:F if !prefer_reference || shifts[j] < -z * errors[j]]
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

# The state of one `rankmeasured`, with its limits.
mutable struct RatioTiming{S}
    sample::S
    reference::Int
    runs::Vector{Int}
    target_seconds::Float64
    rest_seconds::Float64
    tolerance::Float64
    slowdown::Float64
    settle_seconds::Float64
    window::Int
    attempts::Int
    # Measured device seconds so far.
    worked::Float64
    # Untimed lead-in before each timed batch, in timed batches.
    lead::Int
    # Measured device seconds at the last rest.
    rested::Float64
    # The latest reference sample, the first of the next bracket, and whether it followed
    # other candidates as the bracket's second will (not the reference's own samples).
    before::Float64
    chained::Bool
    # The reference level of every counted bracket, and the relative change between the two
    # reference samples of every bracket.
    levels::Vector{Float64}
    drifts::Vector{Float64}
end

measure!(t::RatioTiming, i, n) = (s = t.sample(i, n); t.worked += n * s; s)

"A timed batch of candidate `i` after an untimed lead-in, in steady state."
steadysample!(t::RatioTiming, i) = (measure!(t, i, t.lead * t.runs[i]); measure!(t, i, t.runs[i]))

"""Idle `rest_seconds` and let the reference settle again if the device has measured more
than that since the last rest and settle."""
function rested!(t::RatioTiming)
    t.rest_seconds > 0 && t.worked - t.rested > t.rest_seconds || return t
    sleep(t.rest_seconds)
    settle!(t, typical(t))
    t.rested = t.worked
    return t
end

runsfor(t::RatioTiming, seconds) = clamp(ceil(Int, t.target_seconds / max(seconds, 1e-9)), 1, 1024)

"""Batches of candidate `i` resized to about `target_seconds` when they are off by more than
2x (as after a run count probe in a slow phase), else kept, so that consecutive samples
compare."""
function adjustruns!(t::RatioTiming, i, seconds)
    n = runsfor(t, seconds)
    (n > 2 * t.runs[i] || 2 * n < t.runs[i]) && (t.runs[i] = n)
    return t
end

"The reference's typical time: the median level of the counted brackets, else its latest sample."
typical(t::RatioTiming) = isempty(t.levels) ? t.before : medianof(t.levels)

"""The relative difference two reference samples may have: `tolerance`, or after eight
brackets four robust standard deviations of the brackets' changes if that is more."""
limit(t::RatioTiming) =
    length(t.drifts) < 8 ? t.tolerance : max(t.tolerance, expm1(4 * 1.4826 * medianof(t.drifts)))

agree(t::RatioTiming, a, b) = abs(log(a / b)) <= log1p(limit(t))

"Whether reference samples `w` agree with each other and, given a `level`, lie near it."
settled(t::RatioTiming, w, level) =
    agree(t, minimum(w), maximum(w)) && (level === nothing || medianof(w) <= t.slowdown * level)

"Time the reference until it has settled (see [`rankmeasured`](@ref)) near `level`, if any."
function settle!(t::RatioTiming, level)
    t.chained = false
    for attempt in 1:(level === nothing ? 1 : t.attempts)
        attempt > 1 && sleep(t.rest_seconds)
        recent = Float64[]
        spent = 0.0
        n = t.runs[t.reference]
        while length(recent) < t.window || !settled(t, recent[end-t.window+1:end], level) && spent < t.settle_seconds
            push!(recent, measure!(t, t.reference, n))
            spent += n * last(recent)
        end
        t.before = last(recent)
        adjustruns!(t, t.reference, t.before)
        settled(t, recent[end-t.window+1:end], level) && return t
    end
    return t
end

"""Time `members` after the latest reference sample, then the reference again. Returns each
member's time relative to the reference interpolated to its place, the bracket's reference
level and whether the bracket counts (then its level is recorded). A bracket after a
settle never counts: it only provides a reference sample that follows candidates."""
function bracket!(t::RatioTiming, members)
    chained = t.chained
    times = [steadysample!(t, i) for i in members]
    before = t.before
    after = t.before = steadysample!(t, t.reference)
    t.chained = true
    places = length(members) + 1
    ratios = [s / (before + (after - before) * p / places) for (p, s) in enumerate(times)]
    level = (before + after) / 2
    chained || return ratios, level, false
    counts = agree(t, before, after) && level <= t.slowdown * typical(t)
    push!(t.drifts, abs(log(after / before)))
    if counts
        push!(t.levels, level)
        foreach((i, s) -> adjustruns!(t, i, s), members, times)
    end
    return ratios, level, counts
end

"""Measure `members` in brackets until one counts, the last of `t.attempts` regardless; that
bracket's ratios and reference level. A bracket whose reference ran slow is measured again
once the reference has settled, one whose reference samples only disagree right away."""
function counted!(t::RatioTiming, members)
    for attempt in 1:t.attempts
        t.chained || bracket!(t, members)
        ratios, level, counts = bracket!(t, members)
        (counts || attempt == t.attempts) && return ratios, level
        level > t.slowdown * typical(t) && settle!(t, typical(t))
    end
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
    # A guarded tile whose blocks divide the problem computes what its exact twin computes,
    # which the search measures, plus the edge code. Where an exact tile cannot store the
    # output (an unaligned C), tuningchoices runs its guarded twin instead.
    filter!(c -> isexact(c) || !(M % bm(c) == N % bn(c) == K % bk(c) == 0), base)
    # Reference plans need mapped matrix memory and a compiler phase boundary;
    # operation_tuningchoices keeps only those the device and operation prove.
    Ta === Tb === Float16 && supported(Coop, caps, Ta, Tb) || return base
    return vcat(base, reference_candidates())
end

# Tile order and K stagger change the reference recipes by 3-7% on gfx1151 at
# 2048-4096 (group 1 or 2 ahead of the recipes' 8), so all of them are measured.
# Tuned with padded shared B only: on gfx1151 (measured 2026-12-07) at
# 1024^3, 1024x1024x4096 and 4096^3, swizzled B ran at 0.98-1.02x padded in the K16
# recipe and 0.83-1.01x in the K32 one-buffer recipe (256 VGPRs, scratch), and lifted
# the two-buffer recipe to at most 25.1 TFLOPS, below the best padded recipe (26.8-30.3).
# Swizzled B stays available through `reference_plan(; swizzled_b=true)`.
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
# not `Pipeline{2,true,false}`'s registers two tiles ahead (`register_ahead_schedule`). At most length(tiles) *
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

# Register tiles are tuned with padded shared rows only: on gfx1151 (measured
# 2026-12-07) the best swizzled Float32 tile ran 1-4% below the
# best padded one from 512^3 to 4096^3, its XORs costing 30-75 more VGPRs in the
# outer-product tiles. Swizzled rows stay available through `swizzled_rows`.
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

"""`cfg` with each operand's padded shared rows replaced by their [`row_swizzle`](@ref) in
shared vector units, or `nothing` where a row does not hold a power of two of vectors."""
function swizzled_rows(cfg)
    p = params(cfg)
    units = map(op -> (l = shared_layout(cfg, Val(op)); layout_shape(affine_layout(l))[3 - row_mode(cfg, op)]), (:A, :B))
    all(ispow2, units) || return nothing
    Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,map(u -> row_swizzle(u, 1), units),p.EXACT,p.G,p.I,p.PIPE}
end

function timedlaunches(dev, launches, n)
    start = time_ns()
    for _ in 1:n
        launch!(dev, launches)
    end
    KI.synchronize(dev)
    return (time_ns() - start) * 1e-9 / n
end
