module TuningMeasurementTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
const MB = MantleBLAS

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
mutable struct DriftingDevice
    seconds::Vector{Float64}
    noise::Float64
    clock::Clock
    carry::Vector{Float64}
    switch::Vector{Float64}
    budget::Float64
    limited::Vector{Float64}
    elapsed::Float64
    load::Float64
    calls::Int
    previous::Int
    last::Float64
end
DriftingDevice(seconds; noise=0.006, phase=0, clock=Clock(), carry=zeros(length(seconds)),
               switch=zeros(length(seconds)), budget=Inf, limited=zeros(length(seconds))) =
    DriftingDevice(seconds, noise, clock, carry, switch, budget, limited, 0.0, 0.0, phase, 0, time())
function (d::DriftingDevice)(i, n)
    time() - d.last >= 0.1 && (d.load = 0.0)
    switched = d.previous != 0 && d.previous != i
    t = d.seconds[i] / d.clock(d.elapsed) * (switched ? 1 + d.carry[d.previous] + d.switch[i] : 1)
    d.load > d.budget && (t *= (1 + d.limited[i]) / 0.92)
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

rank(d, reference; prefer_reference=true, rounds=24, finalists=6, rest_seconds=0) =
    MB.rankmeasured(d, length(d.seconds), reference; prefer_reference, rounds, finalists,
                    target_seconds=0.01, rest_seconds, warm_seconds=0)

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
        # A screen shorter than the rest (here 0.2 simulated seconds) is not followed by one.
        short = DriftingDevice(seconds[1:7]; clock=Clock(step=Inf))
        @test (@elapsed rank(short, 1; rest_seconds=0.5)) < 0.5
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
    cooperative = MB.supported(MB.Coop, caps, Float16, Float16)
    cfg = cooperative ? MB.Config{MB.Coop,2,2,2,2,2,(0,1),true,4,Int32,MB.Pipeline{1,true,true}} :
                        MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),true,8,Int32,1}
    T = cooperative ? Float16 : Float32
    MB.fitsdevice(cfg, caps, T) || return
    @testset "tune measures against the untuned choice" begin
        ah = rand(T, 256, 256) .- T(0.5); bh = rand(T, 256, 256) .- T(0.5)
        A = KI.allocate(d, T, size(ah)); copyto!(A, ah)
        B = KI.allocate(d, T, size(bh)); copyto!(B, bh)
        C = KI.allocate(d, Float32, (256, 256)); fill!(C, 7f0)
        clear_tuning!(d)
        untuned = MB.defaultexecution(d, C, A, B, 256, 256, 256)
        @test untuned == MB.selectexecution(d, C, A, B, 256, 256, 256)
        result = tune(C, A, B; configs=(ExecutionChoice(cfg, 1), untuned), rounds=3, target_seconds=0.001)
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
