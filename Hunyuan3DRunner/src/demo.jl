import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Reference image"), steps=RunnerAPI.Scalar("Denoising steps", 10:5:50; default=30),
            resolution=RunnerAPI.Choice("Mesh resolution", [128, 192, 256, 384]; default=192))
outputs() = RunnerAPI.Mesh()
model(; device=RunnerAPI.defaultdevice()) = hunyuan3d(; backend=device)

function (m::Hunyuan3D)(image, steps=30, resolution=192; progress=identity)
    # `rgba8` is `(4, W, H)`; `imagetomesh` takes `(W, H, 4)`.
    vertices, faces = imagetomesh(m, permutedims(RunnerAPI.rgba8(image), (2, 3, 1)); steps, octree=resolution)
    return RunnerAPI.MeshResult((; vertices, faces), "hunyuan3d.obj")
end

function Base.close(m::Hunyuan3D)
    foreach(close, (m.cond, m.dit, m.vae, m.geo))
    Mantle.free!(m.querychunk)
    return nothing
end
