import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image(),)
outputs() = RunnerAPI.Image()
model(; device=RunnerAPI.defaultdevice()) = neurallut(; backend=device)

function (m::NeuralLUT)(image; progress=identity)
    img = RGB.(permutedims(image))
    return permutedims(grade!(m, similar(img), img))
end

