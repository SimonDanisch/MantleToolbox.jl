# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
# The runner draws its starting latents from the global RNG.
function goldencases(m::Hunyuan3DRunner.Hunyuan3D, stored)
    Random.seed!(1)
    return Dict("apple" => m(RunnerAPI.picture(stored["input_apple"]), 10, 128))
end
