import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image(), points=RunnerAPI.Points())
outputs() = RunnerAPI.Mask()

model(; device=RunnerAPI.defaultdevice()) = sam2model(; device)

function (m::SAM2)(image, points; progress=identity)
    isempty(points) && throw(ArgumentError("Click a point on the image"))
    mask = segment(permutedims(image), [(p.column, p.row, p.include) for p in points];
                   model=m, pick=:best, key=hash(image))
    return permutedims(mask)
end

function Base.close(m::SAM2)
    if DEFAULT_MODEL[] === m
        DEFAULT_MODEL[] = nothing
    end
    filter!(entry -> first(entry)[1] != objectid(m), SEGMENTERS)
    close(m.model)
    if m.plans[] !== nothing
        (; feat, prompt) = m.plans[]
        foreach(KA.unsafe_free!, (feat..., prompt...))
        m.plans[] = nothing
        m.prompts[] = nothing
    end
    return nothing
end
