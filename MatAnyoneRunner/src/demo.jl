import DNNKernels: RunnerAPI
using ColorTypes: RGBA, N0f8

inputs() = (clip=RunnerAPI.Video(), seed=RunnerAPI.Image("First-frame foreground mask"))
outputs() = RunnerAPI.Video("Matted clip")

struct VideoMatte{M,D}
    network::M
    device::D
end
model(; device=RunnerAPI.defaultdevice()) = VideoMatte(matanyonemodel(; backend=device), device)
Base.close(m::VideoMatte) = close(m.network)

function (m::VideoMatte)(clip::RunnerAPI.Clip, seed; progress=identity)
    frames = permutedims.(clip.frames)
    h, w = size(first(clip.frames))
    seed = RunnerAPI.resize_image(seed, h, w)
    rgb = RunnerAPI.planar_rgb(seed)
    # Rec. 601 luma, as Colors converts to Gray; ColorTypes alone has no such conversion.
    luma = 0.299f0 .* rgb[:, :, 1] .+ 0.587f0 .* rgb[:, :, 2] .+ 0.114f0 .* rgb[:, :, 3]
    mask = UInt8.(255 .* (luma .> 0.5f0))
    any(!iszero, mask) || throw(ArgumentError("The mask needs a white foreground region"))
    alpha = propagatematte(m.network, m.device, frames, Dict(1 => mask), 10;
                           progress=(i, n) -> progress("Matting frame $i of $n…"))
    output = map(eachindex(frames)) do i
        frame = clip.frames[i]
        [RGBA{N0f8}(red(frame[y,x]), green(frame[y,x]), blue(frame[y,x]), alpha[x,y,i] / 255)
         for y in 1:h, x in 1:w]
    end
    return RunnerAPI.Clip(output, clip.fps)
end
