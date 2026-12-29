"""
Bench harness for SAM 2's attention, as an `include`-able file.

    julia> include("tools/attn_lab.jl")
    julia> warmclock(); breakdown()

The shapes are the encoder's own, read off the exported graph rather than
guessed — `_scaled_dot_product_flash_attention` appears 48 times and **two
shapes are 95% of the arithmetic**:

    (E, Lq, Lk, H, B)        calls   GFLOP   share
    72, 4096, 4096, 8,  1        3   116.0   57%   global blocks
    72,  256,  256, 8, 16       32    77.3   38%   windowed blocks
    everything else             13    10.0    5%

Same two rules as `gemm_lab.jl`, for the same reasons: warm the clock (this card
idles at 210 MHz of 2265 and a cold sample reads as a 2.7x regression), and
reset the `Workspace` per call or the bump allocator OOMs in the loop.
"""

using Lava, DNNKernels, KernelAbstractions, Printf, Statistics
import Mantle
import Shaders
const KA = KernelAbstractions
const DK = DNNKernels

# (E, Lq, Lk, H, B, calls per encode). GFLOP is derived, not stored, so a shape
# edit cannot leave a stale share behind.
const SHAPES = [(72, 4096, 4096, 8, 1, 3),
                (72, 256, 256, 8, 16, 32)]

gflop(E, Lq, Lk, H, B) = 2 * 2 * Lq * Lk * E * H * B / 1e9

const BACKEND = Mantle.Device()
const HEATW = KA.allocate(BACKEND, Float32, 1 << 22)
const HEATV = KA.allocate(BACKEND, Float32, 1 << 22)
const WS = nothing   # `scratch!(nothing, backend, …)` allocates directly
heat(k = 200) = (for _ in 1:k; HEATW .= HEATV .* 1.0001f0 .+ 0.5f0; end)
smclock() = parse(Int, first(split(read(`nvidia-smi --query-gpu=clocks.sm --format=csv,noheader`,
                                        String))))

"Boost the SM clock and report where it landed; under ~2000 the absolute
GFLOP/s is meaningless (ratios survive, which is why variants interleave)."
function warmclock(rounds = 8)
    c = 0
    for _ in 1:rounds
        for _ in 1:10; heat(400); end
        KA.synchronize(BACKEND)
        (c = smclock()) >= 2200 && break
    end
    c
end

"Median of `n` interleaved samples per variant; a sample is `reps` launches
with one sync."
function timedall(fs; n = 9, reps = 4)
    for f in fs; f(); end; KA.synchronize(BACKEND)
    ts = [Float64[] for _ in fs]
    for _ in 1:n
        heat(40)
        for (i, f) in enumerate(fs)
            KA.synchronize(BACKEND)
            t0 = time_ns()
            for _ in 1:reps; f(); end
            KA.synchronize(BACKEND)
            push!(ts[i], (time_ns() - t0) / 1e6 / reps)
        end
    end
    map(median, ts)
end

"q, k, v, out for a shape, in the graph's own `(E, L, H, B)` layout."
function operands(E, Lq, Lk, H, B)
    mk(L, f, s) = (a = KA.allocate(BACKEND, Float16, E, L, H, B);
                   copyto!(a, Float16.(0.4 .* f.(range(0, s, E * L * H * B)))); a)
    (mk(Lq, sin, 9), mk(Lk, cos, 7), mk(Lk, sin, 5),
     KA.allocate(BACKEND, Float32, E, Lq, H, B))
end

"""
    breakdown()

Where `sdpa_coopmat!` spends its time, per stage, on each dominant shape.

The stages are timed in isolation, so they each pay a full sync and the column
sums exceed the fused total — the same caveat as `OPTIMES`. Read the columns
against each other, not the total against the encoder.

The question this exists to answer: is the cooperative-matrix path limited by
its two GEMMs or by the score matrix it materialises? A flash port removes the
matrix and keeps the GEMMs; extending the staged GEMM to `nbatch > 1` does the
opposite. They are very different amounts of work and the split decides which.
"""
function breakdown()
    @printf("%-22s %9s %9s %9s %9s %9s %9s %9s\n",
            "shape", "padK", "padV", "padQ", "gemm1", "softmax", "gemm2", "unpad")
    for (E, Lq, Lk, H, B, calls) in SHAPES
        q, k, v, out = operands(E, Lq, Lk, H, B)
        EP = cld(E, Mantle.GEMM_TILE) * Mantle.GEMM_TILE
        scale = 1 / sqrt(E)
        DK.reset!(WS)
        kp = DK.scratch!(WS, BACKEND, Float16, EP, Lk, H, B)
        vT = DK.scratch!(WS, BACKEND, Float16, Lk, EP, H, B)
        CH = min(Lq, max(Mantle.GEMM_TILE, DK.COOPMAT_QCHUNK[]))
        CH = cld(CH, Mantle.GEMM_TILE) * Mantle.GEMM_TILE
        qc   = DK.scratch!(WS, BACKEND, Float16, CH, EP, H, B)
        S    = DK.scratch!(WS, BACKEND, Float32, CH, Lk, H, B)
        P    = DK.scratch!(WS, BACKEND, Float16, CH, Lk, H, B)
        sums = DK.scratch!(WS, BACKEND, Float32, CH, H, B)
        O    = DK.scratch!(WS, BACKEND, Float32, CH, EP, H, B)
        nch = cld(Lq, CH)

        fs = [() -> DK.launch!(DK.padE, kp, k, E; backend = BACKEND),
              () -> DK.launch!(DK.toLEpad, vT, v, E; backend = BACKEND),
              () -> for q0 in 0:CH:(Lq - 1)
                        DK.launch!(DK.toLEpadchunk, qc, q, E, q0, Lq; backend = BACKEND)
                    end,
              () -> for _ in 1:nch
                        for b in 1:B, h in 1:H
                            DK.MantleBLAS.gemm!(view(S, :, :, h, b), view(qc, :, :, h, b), view(kp, :, :, h, b))
                        end
                    end,
              () -> for _ in 1:nch
                        DK.attnsoftmax!(sums, P, S, scale; backend = BACKEND)
                    end,
              () -> for _ in 1:nch
                        for b in 1:B, h in 1:H
                            DK.MantleBLAS.gemm!(view(O, :, :, h, b), view(P, :, :, h, b), view(vT, :, :, h, b))
                        end
                    end,
              () -> for q0 in 0:CH:(Lq - 1)
                        n = min(CH, Lq - q0)
                        DK.launch!(DK.fromLEpad, view(out, :, (q0+1):(q0+n), :, :), O, sums;
                                   backend = BACKEND)
                    end]
        ts = timedall(fs)
        @printf("%-22s", "E$(E) L$(Lq)x$(Lk) H$(H) B$(B)")
        for t in ts; @printf(" %9.3f", t); end
        g = gflop(E, Lq, Lk, H, B)
        @printf("   sum %7.2f ms   x%d calls = %6.1f ms   %.1f GFLOP\n",
                sum(ts), calls, calls * sum(ts), g)
        q = k = v = out = nothing
        GC.gc()
    end
end
