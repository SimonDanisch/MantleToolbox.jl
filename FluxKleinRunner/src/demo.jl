import DNNKernels: RunnerAPI

inputs() = (prompt=RunnerAPI.Text("Prompt"), references=RunnerAPI.Many(RunnerAPI.Image("Reference images"), 0:2),
            size=RunnerAPI.Choice("Output size", [256, 512, 768, 1024]; default=512))
outputs() = RunnerAPI.Image()

struct FluxKlein{D,A}
    device::D
    assets::A
end

model(; device=RunnerAPI.defaultdevice()) = FluxKlein(device, assets("4B"; precision=:int8))
Base.close(::FluxKlein) = nothing

function (m::FluxKlein)(prompt::AbstractString, references=(), side=512; progress=identity)
    images = RunnerAPI.planar_rgb.(references)
    return RunnerAPI.color_image(generate(prompt; references=images, width=side, height=side,
        variant="4B", precision=:int8, a=m.assets, backend=m.device))
end
