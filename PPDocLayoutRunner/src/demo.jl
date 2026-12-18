import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Document"), threshold=RunnerAPI.Scalar("Confidence", 0.1:0.05:0.95; default=0.5))
outputs() = RunnerAPI.Regions()
model(; device=RunnerAPI.defaultdevice()) = doclayout(; backend=device)

function (m::DocLayout)(image, threshold=0.5; progress=identity)
    return [(; region.kind, region.score, region.box)
            for region in regions(m, permutedims(image); threshold)]
end
