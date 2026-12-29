# Compare generated Whisper attention at its native and rounded sequence lengths.
using DNNKernels, Lava, KernelAbstractions, Printf
import Mantle
const DK = DNNKernels
const KA = KernelAbstractions
include("measure.jl")

back = Mantle.Device()

E, H, B = 64, 20, 1          # head dim, heads, batch — Whisper large-v3-turbo
scale = 1.0f0 / sqrt(Float32(E))

"""Dense fp16 q/k/v at sequence length `L`, in the kernel's own `(E, L, H, B)`."""
function operands(L)
    q = KA.allocate(back, Float16, E, L, H, B)
    k = KA.allocate(back, Float16, E, L, H, B)
    v = KA.allocate(back, Float16, E, L, H, B)
    for a in (q, k, v)
        copyto!(a, Float16.(randn(Float32, E, L, H, B) .* 0.1f0))
    end
    (q, k, v)
end

flops(L) = 2 * 2 * L * L * E * H * B      # QK' and PV, 2 flops per MAC

function arm(L)
    q, k, v = operands(L)
    out = KA.allocate(back, Float32, E, L, H, B)
    ctx = DK.Ctx(back)
    (; L, run = () -> DK.sdpa(ctx, q, k, v, nothing, scale; out))
end

a, b = arm(1500), arm(1536)

ra, rb, ratio, trust = compare(a.run, b.run;
                              labels = ("L1500", "L1536"),
                              sync = () -> KA.synchronize(back))
for (r, x) in ((ra, a), (rb, b))
    @printf("%-18s %8.3f ms  ±%5.1f%%  clock %4.2f  kept %2d  %6.1f TF/s\n",
            r.label, 1e3r.median, 100r.spread, r.clock, r.kept,
            flops(x.L) / r.median / 1e12)
end
@printf("\nratio %.3fx   trustworthy=%s  (effect must exceed BOTH spreads)\n", ratio, trust)
@printf("32 attentions per encode: %.1f ms vs %.1f ms  ->  %+.1f ms on a 124.7 ms encode\n",
        32e3ra.median, 32e3rb.median, 32e3 * (rb.median - ra.median))
