module SplitPartialTests
using Test, MantleBLAS, Mantle
import KernelInterface as KI
import MantleBLAS as MB
using ..TestSupport

# Split-K programs of one shape once took their partials from a module-global cache
# keyed by device and shape, so two programs shared one buffer. Interleaved as
# main 1, main 2, reduce 1, reduce 2, the first reduction summed the second program's
# planes: 2026-12-08 on llvmpipe, 64x64x8192 in four splits gave 16384 instead of 8192.
# Integer sums stay exact in fp32, so both results must match exactly.
function interleaved(d, programs, outputs, expected)
    partials = [last(p).args[2] for p in programs]
    # The split product writes the planes its own reduction reads.
    @test all(first(p).args[1] === P for (p, P) in zip(programs, partials))
    @test !(partials[1] === partials[2])
    fill!(partials[1], 1f0); fill!(partials[2], 2f0)
    KI.synchronize(d)
    @test all(==(1f0), Array(partials[1]))
    MB.launch!(d, [first.(programs)..., last.(programs)...])
    KI.synchronize(d)
    for (C, value) in zip(outputs, expected)
        @test all(==(value), Array(C))
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    @testset "split programs own their partials" begin
        M, N, K = 64, 64, 8192
        plan = testplan(testtile(MB.register_atom(MB.register_lanes(caps)),1,1,1,1,16; facts=caps), caps)
        @test fits(plan, caps)
        choice = ExecutionChoice(plan, 4)
        A = [Mantle.devicearray(d, fill(Float32(v), M, K)) for v in 1:2]
        B = Mantle.devicearray(d, ones(Float32, K, N))
        C = [Mantle.devicearray(d, zeros(Float32, M, N)) for _ in 1:2]
        programs = [MB.gemm_launches(choice, C[i], A[i], B) for i in 1:2]
        interleaved(d, programs, C, (Float32(K), Float32(2K)))
    end
    @testset "split matrix-vector programs own their partials" begin
        M, K = 256, 1024
        A = [Mantle.devicearray(d, fill(Float32(v), M, K)) for v in 1:2]
        x = Mantle.devicearray(d, ones(Float32, K, 1))
        y = [Mantle.devicearray(d, zeros(Float32, M, 1)) for _ in 1:2]
        @test MB.gemvok(A[1])
        programs = [MB.gemv_launches(y[i], A[i], x, 4) for i in 1:2]
        interleaved(d, programs, y, (Float32(K), Float32(2K)))
    end
end
end
