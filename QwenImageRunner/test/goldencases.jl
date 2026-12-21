# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
goldencases(m::QwenImageRunner.QwenImage, stored) = Dict(
    "fox" => m("a red fox sitting in the snow, photograph", [], 256, 8),
    "beach" => m("Change the background to a sunny beach", [RunnerAPI.picture(stored["input_fox"])], 256, 8, 512))
