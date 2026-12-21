using Test, Qwen35Runner

# The uniform API, called as DemoApp calls it, against the answers that
# tools/make_goldens.jl stored on an RTX 4000 Ada.
using DNNKernels: RunnerAPI, readsafetensors
include("goldencases.jl")
@testset "golden answers" begin
    stored = readsafetensors(joinpath(@__DIR__, "golden.safetensors"))
    got = RunnerAPI.answers(Qwen35Runner, goldencases, stored)
    score(case, kind = "answer") = RunnerAPI.similarity(Qwen35Runner.outputs(), got[case], stored["$(kind)_$case"])
    @info "Qwen35Runner golden scores" Dict(case => score(case) for case in keys(got))
    # Scores: share of the stored reply matched before the first differing byte.
    @test score("capital") == 1
end
