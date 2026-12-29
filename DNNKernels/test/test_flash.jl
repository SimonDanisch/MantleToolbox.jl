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

@testset "wide attention with a mask and a partial query chunk" begin
    dev = Mantle.Device()
    rng = MersenneTwister(422)
    e, ev, lk, h, batches = 256, 64, 37, 2, 2
    last_chunk = DNNKernels.ATTENTION_QUERY_CHUNK + 1
    lq = last_chunk + 2
    qh = Float16.(randn(rng, Float32, e, lq, h, batches) .* 0.3f0)
    kh = Float16.(randn(rng, Float32, e, lk, h, batches) .* 0.3f0)
    vh = Float16.(randn(rng, Float32, ev, lk, h, batches))
    maskh = zeros(Float16, lk, lq, 1, batches)
    maskh[1:2:end, :, 1, 1] .= -Inf16
    maskh[2:2:end, :, 1, 2] .= -2
    maskh[:, last_chunk, 1, :] .= -Inf16
    q, k, v, mask = map(x -> Mantle.Buffer(dev, x), (qh, kh, vh, maskh))
    out = Mantle.Buffer(dev, Float16, (ev, lq, h, batches))
    scale = inv(sqrt(Float32(e)))
    g = Mantle.Graph(dev)
    @test DNNKernels.gemm_attention_dispatch!(g, out, q, k, v, scale; name="wide_attention", mask) === out
    plan = Mantle.record!(Mantle.Plan(g))
    try
        Mantle.run!(plan)
        result = Float32.(Array(out))
        @test all(iszero, result[:, last_chunk, :, :])
        for b in 1:batches, head in 1:h
            scores = scale .* (Float32.(kh[:, :, head, b])' * Float32.(qh[:, :, head, b]))
            scores .+= Float32.(maskh[:, :, 1, b])
            rowmax = maximum(scores; dims=1)
            p = exp.(scores .- ifelse.(isfinite.(rowmax), rowmax, 0f0))
            sums = sum(p; dims=1)
            expected = Float32.(vh[:, :, head, b]) * (p ./ ifelse.(iszero.(sums), 1f0, sums))
            @test maximum(abs, result[:, :, head, b] .- expected) < 0.002
        end
    finally
        Mantle.free!(plan)
        foreach(Mantle.free!, (q, k, v, mask, out))
    end
end
