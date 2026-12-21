using Test, Trellis2Runner, Mantle
include("test_decodergraph.jl")
test_sparse_decoder_graph(Trellis2Runner,Mantle.Device())

# The uniform API, called as DemoApp calls it, against the answers that
# tools/make_goldens.jl stored on an RTX 4000 Ada.
using DNNKernels: RunnerAPI, readsafetensors
include("goldencases.jl")
@testset "golden answers" begin
    stored = readsafetensors(joinpath(@__DIR__, "golden.safetensors"))
    got = RunnerAPI.answers(Trellis2Runner, goldencases, stored)
    score(case, kind = "answer") = RunnerAPI.similarity(Trellis2Runner.outputs(), got[case], stored["$(kind)_$case"])
    @info "Trellis2Runner golden scores" Dict(case => score(case) for case in keys(got))
    # Scores: shared surface cells of a 64^3 grid (intersection over union).
    @test score("apple") > 0.9
end
