import DNNKernels: RunnerAPI

inputs() = (clip=RunnerAPI.Video(),)
outputs() = RunnerAPI.Video("Upscaled clip")
model(; device=RunnerAPI.defaultdevice()) = basicvsrppmodel(; backend=device)
Base.close(m::BasicVSRPP) = close(m.model)

function (m::BasicVSRPP)(clip::RunnerAPI.Clip; progress=identity)
    output = Matrix[]
    for start in 1:5:length(clip.frames)
        progress("Upscaling frame $start of $(length(clip.frames))…")
        n = min(5, length(clip.frames) - start + 1)
        batch = Array{Float32}(undef, 64, 64, 3, 5, 1)
        for i in 1:5
            image = RunnerAPI.resize_image(clip.frames[start + min(i, n) - 1], 64, 64)
            batch[:, :, :, i, 1] = RunnerAPI.planar_rgb(image)
        end
        frames = Array(upscale(m, batch))
        for i in 1:n
            push!(output, RunnerAPI.color_image(view(frames, :, :, :, i, 1)))
        end
    end
    return RunnerAPI.Clip(output, clip.fps)
end
