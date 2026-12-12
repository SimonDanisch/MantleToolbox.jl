using Test, Random, DNNKernels
import Mantle

# Sampling candidates on the device: the K best in the argmax order, best first.
# Equal values keep ascending indices and NaN ranks above every number.
@testset "device top-K is the argmax order" begin
    dev = Mantle.Device()
    rng = MersenneTwister(29)
    n = 248320
    cases = Vector{Float32}[randn(rng, Float32, n)]
    tie = randn(rng, Float32, n); tie[[1000, 200000, 7, 123456]] .= 50f0; push!(cases, tie)
    # Many equal values spread over parts, so the merge must interleave runs.
    push!(cases, round.(randn(rng, Float32, n)))
    nan = randn(rng, Float32, n); nan[777] = NaN32; nan[5] = 1f6; push!(cases, nan)
    # The top entries all fall into one part.
    clustered = randn(rng, Float32, n); clustered[1:100] .= 10f0 .+ (100:-1:1); push!(cases, clustered)
    odd = randn(rng, Float32, 1001); odd[end] = 99f0; push!(cases, odd)
    # Fewer values than the first pass has parts: most parts are empty.
    short = randn(rng, Float32, 100); short[3] = -Inf32; push!(cases, short)
    push!(cases, fill(-Inf32, 300))
    for x in cases, K in (1, 20, 64)
        xb = Mantle.Buffer(dev, x); out = Mantle.Buffer(dev, Int32, (2K,))
        g = Mantle.Graph(dev)
        DNNKernels.declare_topk!(g, out, xb, Val(K); name = "candidates")
        Mantle.runonce!(g)
        got = Array(Mantle.storage(out))
        want = sortperm(x; lt = (a, b) -> isless(b, a), alg = Base.Sort.DEFAULT_STABLE)[1:K]
        @test got[1:K] == want .- 1
        @test isequal(reinterpret(Float32, got[K+1:2K]), x[want])
        @test got[1] == argmax(x) - 1
        foreach(Mantle.free!, (xb, out))
    end
end
