using Test, DNNKernels, Mantle, Random, LinearAlgebra

@testset "generated attention with exact and partial tiles" begin
    dev = Mantle.Device()
    rng = MersenneTwister(73)
    for (e, ev, lq, lk, h, batches) in ((64, 64, 128, 128, 2, 1),
                                        (72, 72, 37, 61, 2, 2),
                                        (128, 64, 11, 193, 1, 1))
        qh = Float16.(randn(rng, Float32, e, lq, h, batches) .* 0.2f0)
        kh = Float16.(randn(rng, Float32, e, lk, h, batches) .* 0.2f0)
        vh = Float16.(randn(rng, Float32, ev, lk, h, batches))
        q, k, v = map(x -> Mantle.Buffer(dev, x), (qh, kh, vh))
        out = Mantle.Buffer(dev, Float16, (ev, lq, h, batches))
        scale = inv(sqrt(Float32(e)))
        g = Mantle.Graph(dev)
        @test DNNKernels.MantleBLAS.attention_dispatch!(g, out, q, k, v; name = "attention", scale) === out
        plan = Mantle.record!(Mantle.Plan(g))
        try
            Mantle.run!(plan)
            result = Float32.(Array(out))
            for b in 1:batches, head in 1:h
                scores = scale .* (Float32.(kh[:, :, head, b])' * Float32.(qh[:, :, head, b]))
                p = exp.(scores .- maximum(scores; dims = 1))
                expected = Float32.(vh[:, :, head, b]) * (p ./ sum(p; dims = 1))
                @test maximum(abs, result[:, :, head, b] .- expected) < 0.004
            end
        finally
            Mantle.free!(plan)
            foreach(Mantle.free!, (q, k, v, out))
        end
    end
end
