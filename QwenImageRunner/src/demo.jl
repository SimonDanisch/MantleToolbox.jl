import DNNKernels: RunnerAPI

inputs() = (prompt=RunnerAPI.Text("Prompt"), references=RunnerAPI.Many(RunnerAPI.Image("Reference images"), 0:12),
            size=RunnerAPI.Choice("Output size", [256, 512, 768, 1024]; default=512),
            steps=RunnerAPI.Scalar("Denoising steps", 4:2:50; default=20),
            reference_size=RunnerAPI.Choice("Reference size", [512, 768, 1024]; default=512))
outputs() = RunnerAPI.Image()

struct QwenImage{D}
    device::D
end

model(; device=RunnerAPI.defaultdevice()) = QwenImage(device)
Base.close(::QwenImage) = nothing

function (m::QwenImage)(prompt::AbstractString, references=(), side=512, steps=20, reference_size=1024;
                       progress=identity)
    image = if isempty(references)
        generate(prompt; width=side, height=side, steps, backend=m.device)
    else
        generate(prompt, collect(RunnerAPI.rgba8.(references)); width=side, height=side, steps,
                 resolution=reference_size, backend=m.device)
    end
    return RunnerAPI.color_image(image)
end
