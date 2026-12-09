module TuningMeasurementTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
const MB = MantleBLAS
using ..TestSupport

# Relative clock of a device under a long search, shaped like a gfx1151 APU under tune's
# former loop: full clock until a power limit `drop` lower takes over at `step` seconds,
# then a clock wandering by `wander` with `period`.
struct Clock
    step::Float64
    drop::Float64
    wander::Float64
    period::Float64
    phase::Float64
end
Clock(; step=0.5, drop=0.08, wander=0.03, period=0.7, phase=0.0) = Clock(step, drop, wander, period, phase)
(c::Clock)(t) = t < c.step ? 1.0 : 1 - c.drop + c.wander * sin(2π * t / c.period + c.phase)

# Simulated seconds [start, stop) in which candidate i runs factors[i] times slower.
struct SlowPhase
    start::Float64
    stop::Float64
    factors::Vector{Float64}
end

# `seconds[i]` is candidate i's time per run at full clock; every sample has
# deterministic uniform noise of relative amplitude `noise`.
# Right after a switch from candidate j to i, a batch of i changes by `carry[j] +
# switch[i]` (relative); a batch following one of its own does not. On gfx1151 a plan
# ran up to 2% faster or slower at 4096^3 depending on the kernel before it, and at
# 3072^3 the K16 plan measured 1.3% ahead of the untuned plan right after switches but
# not after a batch of its own.
# After `budget` simulated seconds of work the device is at a power limit: everything
# runs 8% slower and candidate i changes by a further `limited[i]`, as the K16 plan
# was 1% ahead of the untuned plan at 3072^3 there and not at rested clocks. A real
# pause of 0.1 s or more between samples (tune's rest) lifts the limit.
# For its first `wake` simulated seconds of work after such a pause, and at the start,
# candidate i runs `waking[i]` times slower, and in each of `phases` by that phase's
# factor: kernel-dependent slow phases, as on an RTX 3070 Laptop GPU through Vulkan.
# From its third consecutive batch on, candidate i runs `sustained[i]` times slower, as
# the untuned choice ran 10% slower after itself than after other kernels on that GPU.
# For `transient_seconds` simulated seconds after a switch, candidate i runs `transient[i]`
# times its usual time, as kernels ran up to 15% faster or slower for 50-100 ms there.
mutable struct DriftingDevice
    seconds::Vector{Float64}
    noise::Float64
    clock::Clock
    carry::Vector{Float64}
    switch::Vector{Float64}
    budget::Float64
    limited::Vector{Float64}
    wake::Float64
    waking::Vector{Float64}
    phases::Vector{SlowPhase}
    sustained::Vector{Float64}
    streak::Int
    transient::Vector{Float64}
    transient_seconds::Float64
    since::Float64
    elapsed::Float64
    load::Float64
    calls::Int
    previous::Int
    last::Float64
end
DriftingDevice(seconds; noise=0.006, phase=0, clock=Clock(), carry=zeros(length(seconds)),
               switch=zeros(length(seconds)), budget=Inf, limited=zeros(length(seconds)), wake=0.0,
               waking=ones(length(seconds)), phases=SlowPhase[], sustained=ones(length(seconds)),
               transient=ones(length(seconds)), transient_seconds=0.0) =
    DriftingDevice(seconds, noise, clock, carry, switch, budget, limited, wake, waking, phases, sustained, 0,
                   transient, transient_seconds, 0.0, 0.0, 0.0, phase, 0, time())
function (d::DriftingDevice)(i, n)
    time() - d.last >= 0.1 && (d.load = 0.0)
    switched = d.previous != 0 && d.previous != i
    t = d.seconds[i] / d.clock(d.elapsed) * (switched ? 1 + d.carry[d.previous] + d.switch[i] : 1)
    d.load > d.budget && (t *= (1 + d.limited[i]) / 0.92)
    d.load < d.wake && (t *= d.waking[i])
    for p in d.phases
        p.start <= d.elapsed < p.stop && (t *= p.factors[i])
    end
    d.streak = d.previous == i ? d.streak + 1 : 1
    d.streak > 2 && (t *= d.sustained[i])
    d.since = switched ? 0.0 : d.since
    d.since < d.transient_seconds && (t *= d.transient[i])
    d.since += n * t
    d.elapsed += n * t
    d.load += n * t
    d.calls += 1
    d.previous = i
    d.last = time()
    return t * (1 + d.noise * jitter(d.calls))
end
# Uniform in [-1, 1), from a SplitMix64 step of the call count.
function jitter(k)
    x = UInt64(k) * 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    x ⊻= x >> 31
    return 2 * (x >> 11) / 2.0^53 - 1
end

# A lead-in of one batch keeps the final as short as the screen's samples unless a test
# needs the long one.
rank(d, reference; prefer_reference=true, rounds=24, finalists=6, rest_seconds=0, lead_seconds=0.01, kw...) =
    MB.rankmeasured(d, length(d.seconds), reference; prefer_reference, rounds, finalists,
                    target_seconds=0.01, rest_seconds, lead_seconds, kw...)

# Candidate i's estimate relative to the reference's, and the truth.
estimated(m, i, reference) = m.seconds[findfirst(==(i), m.order)] / m.seconds[findfirst(==(reference), m.order)]
truth(d, i, reference) = d.seconds[i] / d.seconds[reference]

# 200 candidates as tune's pool at 1024^3 on gfx1151 (see below), the untuned plan 190, a
# plan 1.5% faster next to it (188), the others 10-60% slower, at a steady clock.
function slowpool(; kw...)
    seconds = [1.1e-4 + 1e-6 * (i % 50) for i in 1:200]
    seconds[190] = 1e-4
    seconds[188] = 0.985e-4
    return DriftingDevice(seconds; clock=Clock(step=Inf), kw...)
end

# Every estimate within 5% of the truth, the faster plan picked.
function measuredtruly(d, m; reference=190)
    @test first(m.order) == 188
    @test sort(m.order) == 1:length(d.seconds)
    @test all(i -> isapprox(estimated(m, i, reference), truth(d, i, reference); rtol=0.05), 1:length(d.seconds))
end

function cpu()
    @testset "a drifting clock does not decide the ranking" begin
        # 200 candidates as tune's pool at 1024^3 on gfx1151: most clearly slower, the
        # untuned plan (190) at the end, a plan 1.5% faster next to it (188), and a
        # Config 3% slower in the middle (100). On HP the former loop ranked such a
        # Config first; driven by this device with the clock of period 2 s and phase
        # 3.5, the 7aa26421 loop (five rounds, alternating order, median) does too, with
        # the untuned plan third.
        for clock in (Clock(step=3.5, period=2.0, phase=3.5),
                      [Clock(; step=3.5, period, phase) for period in (0.7, 1.5, 2.5) for phase in (0, π/2, π, 3π/2)]...)
            seconds = [1.2e-4 + 1e-6 * (i % 50) for i in 1:200]
            seconds[190] = 1e-4
            seconds[188] = 0.985e-4
            seconds[100] = 1.03e-4
            m = rank(DriftingDevice(seconds; clock), 190)
            @test first(m.order) == 188
            @test findfirst(==(190), m.order) < findfirst(==(100), m.order)
            @test sort(m.order) == 1:200
            @test issorted(m.seconds[2:end])
            # Estimates are on the reference's scale, within the noise of the truth.
            @test m.seconds[1] / m.seconds[findfirst(==(190), m.order)] ≈ 0.985 rtol=0.005
            @test m.seconds[findfirst(==(100), m.order)] / m.seconds[findfirst(==(190), m.order)] ≈ 1.03 rtol=0.02
        end
        # The fastest candidate anywhere in the pool.
        for best in (5, 120, 195)
            seconds = [1.2e-4 + 1e-6 * (i % 50) for i in 1:200]
            seconds[190] = 1e-4
            seconds[best] = 0.98e-4
            @test first(rank(DriftingDevice(seconds; clock=Clock(step=1.0)), 190).order) == best
        end
    end
    @testset "the reference is kept unless a finalist beats it beyond the noise" begin
        # Six finalists as fast as the reference with 1.2% noise per sample: a pick by
        # median alone takes another finalist almost always, the noise rule rarely.
        kept = count(1:40) do phase
            first(rank(DriftingDevice(fill(1e-4, 7); noise=0.02, phase=10_000phase), 3).order) == 3
        end
        @test kept >= 34
        unpreferred = count(1:40) do phase
            m = rank(DriftingDevice(fill(1e-4, 7); noise=0.02, phase=10_000phase), 3; prefer_reference=false)
            @test m.seconds[1] == minimum(m.seconds)
            first(m.order) == 3
        end
        @test unpreferred <= 20
        # A finalist 2% faster, with 0.35% noise per sample, is picked.
        seconds = fill(1e-4, 7)
        seconds[5] = 0.98e-4
        @test all(phase -> first(rank(DriftingDevice(seconds; phase=10_000phase), 3).order) == 5, 1:40)
        # Only the reference: a single candidate.
        @test rank(DriftingDevice([1e-4]), 1).order == [1]
        @test_throws ArgumentError rank(DriftingDevice([1e-4, 1e-4]), 3)
    end
    @testset "balanced orders" begin
        for n in 1:9
            orders = MB.balancedorders(n)
            @test length(orders) == (iseven(n) ? n : 2n)
            @test all(o -> sort(o) == 1:n, orders)
            per = length(orders) ÷ n
            @test all(i -> count(o -> first(o) == i, orders) == per, 1:n)
            follows = zeros(Int, n, n)
            for o in orders, (a, b) in zip(o, o[2:end])
                follows[a, b] += 1
            end
            @test all(follows[a, b] == (a == b ? 0 : per) for a in 1:n, b in 1:n)
        end
        @test MB.balancedorders(0) == [Int[]]
    end
    @testset "a kernel's effect on the next does not decide the ranking" begin
        # All as fast as the reference (1). Whatever follows finalist 4 runs 2% faster,
        # whatever follows finalist 6 2% slower; finalist 5 runs 2% faster right after
        # any other kernel. Timed right after switches, in rotating order, 5 or the
        # finalist after 4 was picked in most tunes.
        kept = count(1:20) do phase
            carry = zeros(7); carry[4] = -0.02; carry[6] = 0.02
            switch = zeros(7); switch[5] = -0.02
            first(rank(DriftingDevice(fill(1e-4, 7); carry, switch, phase=10_000phase), 1).order) == 1
        end
        @test kept >= 18
    end
    @testset "the finalists run at rested clocks after a long screen" begin
        # 300 candidates take about 6.6 simulated seconds to screen, so the screen ends at
        # the power limit; the final rounds take about 3.4 s, within the budget. Finalist
        # 3 is 1.5% faster only at the limit.
        seconds = [1.2e-4 + 1e-6 * (i % 50) for i in 1:300]
        seconds[1] = seconds[3] = 1e-4
        seconds[2:2:12] .= 1.004e-4
        limited = zeros(300); limited[3] = -0.015
        device() = DriftingDevice(seconds; clock=Clock(step=Inf), budget=4.0, limited)
        @test first(rank(device(), 1).order) == 3
        rested = @elapsed m = rank(device(), 1; rest_seconds=0.2)
        @test first(m.order) == 1
        @test rested >= 0.2
        # A measurement shorter than the rest (here about 0.7 simulated seconds) has none.
        short = DriftingDevice(seconds[1:7]; clock=Clock(step=Inf))
        @test (@elapsed rank(short, 1; rest_seconds=1.0, rounds=3)) < 1.0
    end
    @testset "a reference sample from a slow phase does not rank its brackets" begin
        # The reference alone runs 8x slower for a quarter of a simulated second during the
        # screen, a sample or two. Interpolated, the brackets that sample ends and starts
        # ranked their candidates up to 7x faster than they are, as the finalists.
        factors = ones(200); factors[190] = 8
        for start in (0.6, 1.5, 3.5)
            d = slowpool(phases=[SlowPhase(start, start + 0.25, factors)])
            measuredtruly(d, rank(d, 190))
        end
    end
    @testset "measurement waits for a slow start to end" begin
        # For its first simulated second of work after idling, at the start and after the
        # rest, the device runs the reference 8x and the others 3-8x slower, longer than a
        # fixed warm-up of a quarter second: the screen's first brackets and the first final
        # rounds lie in that phase, and the reference times there agree with each other.
        waking = [3 + 5 * (i % 7) / 6 for i in 1:200]; waking[190] = 8
        for wake in (0.6, 1.0)
            d = slowpool(; wake, waking)
            measuredtruly(d, rank(d, 190; rest_seconds=0.2))
        end
    end
    @testset "a slow phase under load is waited out" begin
        # 2.6-30x slower kernels (the reference 16x) from 2 to 4 simulated seconds into the
        # screen, as the 140 W limit throttles Vulkan dispatches on an RTX 3070 Laptop GPU.
        factors = [2.6 + 27.4 * (i % 11) / 10 for i in 1:200]; factors[190] = 16
        d = slowpool(phases=[SlowPhase(2.0, 4.0, factors)])
        measuredtruly(d, rank(d, 190))
        # A throttle that lasts as long as the load (there were none at half duty): the
        # reference does not settle within `settle_seconds`, so the device idles
        # `rest_seconds`, which ends it, and the reference settles again.
        d = slowpool(budget=2.0, limited=factors .- 1)
        rested = @elapsed m = rank(d, 190; rest_seconds=0.2, settle_seconds=0.5)
        @test rested >= 0.2
        measuredtruly(d, m)
    end
    @testset "a screen ratio needs a second one before the final" begin
        # The reference alone runs 1.3x slower for half a simulated second, within the slow
        # limit, so the brackets inside count and rank their 16-24 candidates ahead of plan
        # 188: the six fastest of them would have been the finalists.
        factors = ones(200); factors[190] = 1.3
        for start in (1.0, 2.0)
            d = slowpool(phases=[SlowPhase(start, start + 0.5, factors)])
            m = rank(d, 190)
            @test first(m.order) == 188
            @test estimated(m, 188, 190) ≈ 0.985 rtol=0.005
        end
    end
    @testset "a settle's reference samples are not compared with a bracket's" begin
        # The reference runs 10% slower from its third consecutive sample on, so a settle
        # ends at that time while a bracket's closing sample follows candidates. Compared
        # with each other, every bracket after a settle disagreed and settled again.
        sustained = ones(200); sustained[190] = 1.1
        factors = ones(200); factors[190] = 8
        d = slowpool(; sustained, phases=[SlowPhase(1.5, 1.75, factors)])
        measuredtruly(d, rank(d, 190))
        quiet = slowpool(; sustained)
        measuredtruly(quiet, rank(quiet, 190))
        @test d.calls < 1.2 * quiet.calls
    end
    @testset "the final does not rank kernels by their state right after a switch" begin
        # For 50 simulated ms after a switch the reference runs 15% slower and candidates
        # 1-50 10% faster, as at 1024x1024x4096 on an RTX 3070 Laptop GPU. Candidate 7 is 3%
        # slower than the reference and right after switches measured 19% faster.
        transient = ones(200); transient[1:50] .= 0.9; transient[190] = 1.15
        d = slowpool(; transient, transient_seconds=0.05)
        d.seconds[7] = 1.03e-4
        m = rank(d, 190; lead_seconds=0.1)
        @test first(m.order) == 188
        @test estimated(m, 188, 190) ≈ 0.985 rtol=0.01
        @test estimated(m, 7, 190) ≈ 1.03 rtol=0.02
        # With a lead-in of one batch it is picked.
        d = slowpool(; transient, transient_seconds=0.05)
        d.seconds[7] = 1.03e-4
        @test first(rank(d, 190; lead_seconds=0.01).order) == 7
    end
    @testset "bracket limits" begin
        d = slowpool()
        @test_throws ArgumentError rank(d, 190; slowdown=1.02)
        @test_throws ArgumentError rank(d, 190; window=1)
        @test_throws ArgumentError rank(d, 190; attempts=0)
        @test_throws ArgumentError rank(d, 190; lead_seconds=-1)
    end
    @testset "few rounds" begin
        seconds = fill(1e-4, 3)
        seconds[2] = 0.9e-4
        for rounds in (1, 2, 3)
            m = rank(DriftingDevice(seconds; noise=0.0, clock=Clock(step=10.0)), 1; rounds)
            @test first(m.order) == 2
            @test m.seconds[1] / m.seconds[2] ≈ 0.9 rtol=1e-6
        end
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    cooperative = Mantle.supports(caps, Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
    cfg = testplan(cooperative ? testtile(MB.Coop,2,2,2,2,2; facts=caps) :
                                 testtile(MB.register_atom(MB.register_lanes(caps)),1,1,2,2,16; facts=caps), caps)
    T = cooperative ? Float16 : Float32
    fits(cfg, caps) || return
    @testset "tune measures against the untuned choice" begin
        ah = rand(T, 256, 256) .- T(0.5); bh = rand(T, 256, 256) .- T(0.5)
        A = KI.allocate(d, T, size(ah)); copyto!(A, ah)
        B = KI.allocate(d, T, size(bh)); copyto!(B, bh)
        C = KI.allocate(d, Float32, (256, 256)); fill!(C, 7f0)
        clear_tuning!(d)
        untuned = MB.derivedexecution(d, C, A, B)
        @test untuned == MB.selectexecution(d, C, A, B, 256, 256, 256)
        result = tune(C, A, B; configs=(ExecutionChoice(cfg, 1), untuned), rounds=3, target_seconds=0.001, verbose=false)
        @test untuned in result.ranking
        @test all(==(7f0), Array(C)) && Array(A) == ah && Array(B) == bh
        # The pick is the untuned choice or estimated faster than it.
        k = findfirst(==(untuned), result.ranking)
        @test k == 1 || result.seconds[1] < result.seconds[k]
        @test issorted(result.seconds[2:end]) && all(>(0), result.seconds)
        for choice in result.ranking
            fill!(C, 7f0)
            gemm!(C, A, B; ranking=(choice,)); KI.synchronize(d)
            @test Array(C) ≈ Float32.(ah) * Float32.(bh) rtol=2e-3
        end
        clear_tuning!(d)
    end
end
end
