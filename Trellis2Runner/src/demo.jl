import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Reference image"),
            texture=RunnerAPI.Choice("Texture size", [512, 1024, 2048]; default=1024))
outputs() = RunnerAPI.Mesh()

struct TrellisGenerator{D}
    device::D
end
model(; device=RunnerAPI.defaultdevice()) = TrellisGenerator(device)
Base.close(::TrellisGenerator) = nothing

function (m::TrellisGenerator)(image, texture=1024; progress=identity)
    progress("Loading TRELLIS.2…")
    pipeline = Trellis2(; backend=m.device, cascade=false)
    mesh = try
        generate(pipeline, RunnerAPI.rgba8(image); texture, release=true)
    catch
        Mantle.release!(pipeline)
        rethrow()
    end
    return RunnerAPI.MeshResult(mesh, "trellis2.glb")
end
