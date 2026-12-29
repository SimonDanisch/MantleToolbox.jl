# Tune the generated packed INT8 plans on Horizon prefill shapes.
using DNNKernels, Mantle, MantleBLAS, KernelAbstractions, Random

const HORIZON_LAYER_GEMMS = ((53248, 5120, "swiglu gate+up"),
                             (10240, 5120, "qkv"),
                             (5120, 8192, "attention out"),
                             (5120, 26624, "ffn down"))

function bench_q8_tiles(backend; shapes = HORIZON_LAYER_GEMMS, widths = (128, 256),
                        rounds = 12)
    dev = DNNKernels.caps(backend)
    dev.coopmat && dev.coopmatsubgroup == 32 && dev.tile == 16 ||
        error("no cooperative matrix support to sweep")
    rng = MersenneTwister(97)
    for (m, k, label) in shapes
        a = DNNKernels.quantizeint8(backend,
            DNNKernels.toback(backend, randn(rng, Float16, m, k) .* Float16(.02)))
        weights = MantleBLAS.PackedInt8Weights(a.q, a.scale, m)
        for n in widths
            b = DNNKernels.toback(backend, randn(rng, Float16, k, n) .* Float16(.1))
            c = KernelAbstractions.allocate(backend, Float16, m, n)
            result = MantleBLAS.tune(c, weights, b; rounds)
            op = MantleBLAS.PackedInt8Operation(c, weights, b)
            println((; label, m, n, k, spec = MantleBLAS.plan_spec(first(result.ranking).config, op),
                      ms = 1000minimum(result.seconds)))
        end
    end
    nothing
end
