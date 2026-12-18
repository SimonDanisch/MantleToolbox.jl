import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Document"),)
outputs() = RunnerAPI.Image()
model(; device=RunnerAPI.defaultdevice()) = uvdoc(; backend=device)
(m::UVDoc)(image; progress=identity) = permutedims(unwarp(m, permutedims(image)))
