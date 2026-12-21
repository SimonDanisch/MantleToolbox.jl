# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
# The runner draws its seed from the global RNG.
function goldencases(m::IdeogramRunner.Resident512, stored)
    Random.seed!(1)
    fox = m("a red fox sitting in the snow, photograph")
    Random.seed!(2)
    beach = m("Change the background to a sunny beach", [RunnerAPI.picture(stored["input_fox"])])
    return Dict("fox" => fox, "beach" => beach)
end
