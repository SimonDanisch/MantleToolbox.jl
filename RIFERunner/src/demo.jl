import DNNKernels: RunnerAPI

inputs() = (first_frame=RunnerAPI.Image("First frame"), second_frame=RunnerAPI.Image("Second frame"),
            position=RunnerAPI.Scalar("Frame position", 0.0:0.05:1.0; default=0.5))
outputs() = RunnerAPI.Image()
model(; device=RunnerAPI.defaultdevice()) = rife(; backend=device)
Base.close(m::RIFE) = release!(m)

function (m::RIFE)(first_frame, second_frame, position=0.5; progress=identity)
    w, h = framesize(m)
    a, b = map((first_frame, second_frame)) do image
        RGB.(permutedims(RunnerAPI.resize_image(image, h, w)))
    end
    return permutedims(interpolate!(similar(a), m, a, b; t=position))
end
