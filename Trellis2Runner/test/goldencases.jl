# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
goldencases(m::Trellis2Runner.TrellisGenerator, stored) =
    Dict("apple" => m(RunnerAPI.picture(stored["input_apple"]), 512))
