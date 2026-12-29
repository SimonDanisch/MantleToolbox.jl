using Test, DNNKernels, Mantle, KernelAbstractions, Random

@testset "direct int8 cooperative GEMM" begin
    backend = Mantle.defaultbackend()
    dev = DNNKernels.caps(backend)
    if dev.coopmat && dev.coopmatsubgroup == 32 && dev.tile == 16
        rng = MersenneTwister(73)
        a = DNNKernels.quantizeint8(backend,
            DNNKernels.toback(backend, randn(rng, Float16, 256, 256)))
        q, scale = Array(a.q), Array(a.scale)
        weights = Float32[Float16(DNNKernels.q8byte(q[cld(i,4),j], (i-1)%4)*scale[i])
                          for i in 1:256, j in 1:256]
        bh = randn(rng, Float16, 256, 128)
        b = DNNKernels.toback(backend, bh)
        biash = randn(rng, Float32, 256)
        bias = DNNKernels.toback(backend, biash)
        c = KernelAbstractions.allocate(backend, Float16, 256, 128)
        reference = Float16.(weights*Float32.(bh) .+ biash)
        dev = Mantle.Device(backend)
        for n in (128, 16, 17)
            bn = n == 128 ? b : DNNKernels.toback(backend, bh[:, 1:n])
            cn = n == 128 ? c : similar(c, 256, n)
            generated = DNNKernels.generated_q8_choice(dev, cn, a, bn, bias, identity)
            @test generated !== nothing
            DNNKernels.MantleBLAS.gemm!(cn, generated.weight, bn; bias,
                                       ranking = (generated.choice,))
            got = Float32.(Array(cn))
            expected = Float32.(reference[:, 1:n])
            @test all(isfinite, got)
            @test maximum(abs, got .- expected) <= 0.002maximum(abs, expected)
        end
    else
        @test_skip false
    end
end

@testset "generated INT8 GEMM scales the accumulator" begin
    backend = Mantle.defaultbackend()
    dev = Mantle.Device(backend)
    if DNNKernels.late_q8_scaling(dev, Float16, 256, 512, 1024)
        rng = MersenneTwister(19)
        for (m, k, n) in ((256, 512, 1024), (256, 1024, 1025))
            a = DNNKernels.quantizeint8(backend,
                DNNKernels.toback(backend, Float16.(0.05f0 .* randn(rng, Float32, m, k))))
            q, scale = Array(a.q), Array(a.scale)
            qf = Float32[DNNKernels.q8byte(q[cld(i, 4), j], (i - 1) % 4) for i in 1:m, j in 1:k]
            bh = Float16.(randn(rng, Float32, k, n))
            biash = randn(rng, Float32, m)
            exact = scale .* (qf * Float32.(bh)) .+ biash
            b = DNNKernels.toback(backend, bh)
            bias = DNNKernels.toback(backend, biash)
            epi(x) = max(x, 0f0)
            for T in (Float32, Float16)
                c = KernelAbstractions.allocate(backend, T, m, n)
                generated = DNNKernels.generated_q8_choice(dev, c, a, b, bias, epi; scale_after = true)
                @test generated !== nothing
                DNNKernels.MantleBLAS.gemm!(c, generated.weight, b; bias, epi,
                                           ranking = (generated.choice,))
                tol = T === Float32 ? 1e-4 : 2e-3
                @test maximum(abs, Float32.(Array(c)) .- max.(exact, 0f0)) <= tol * maximum(abs, exact)
            end
        end
    else
        @test_skip false
    end
end
