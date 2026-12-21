# The golden cases: the uniform API, called as DemoApp calls it, on the inputs in
# golden.safetensors. runtests.jl compares the outputs with the answers stored there;
# tools/make_goldens.jl stores them.
function goldencases(m::MatAnyoneRunner.VideoMatte, stored)
    frames = stored["input_frames"]                       # (W, H, 3, frames)
    clip = RunnerAPI.Clip([RunnerAPI.picture(frames[:, :, :, i]) for i in axes(frames, 4)], 24.0)
    return Dict("matte" => m(clip, RunnerAPI.picture(stored["input_mask"])))
end
