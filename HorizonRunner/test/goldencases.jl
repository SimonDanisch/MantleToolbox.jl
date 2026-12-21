# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
goldencases(m::HorizonRunner.HorizonChat, stored) = Dict(
    "capital" => m([RunnerAPI.Message(("user", "What is the capital of France? Answer in one sentence."))], 48, "low"))
