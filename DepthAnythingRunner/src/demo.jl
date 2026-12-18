import DNNKernels: RunnerAPI
using ColorTypes: Gray

inputs() = (image=RunnerAPI.Image(),)
outputs() = RunnerAPI.Image("Depth")
model(; device=RunnerAPI.defaultdevice()) = depthanything(; backend=device)
function Base.close(m::DepthAnything)
    close(m.model)
    KA.unsafe_free!(m.input)
    return nothing
end

function (m::DepthAnything)(image; progress=identity)
    depth = Array(depthmap!(m, RGB.(permutedims(image))))
    depth = permutedims(reshape(depth, size(depth, 1), size(depth, 2)))
    lo, hi = extrema(depth)
    return Gray.(hi > lo ? (depth .- lo) ./ (hi - lo) : zero(depth))
end
