import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Noisy render"), albedo=RunnerAPI.Image("Albedo"),
            normal=RunnerAPI.Image("Normal map"), clean_aux=RunnerAPI.Toggle("Albedo and normals are already clean"))
outputs() = RunnerAPI.Image()
model(; device=RunnerAPI.defaultdevice()) = OIDNDenoiser(; backend=device)
Base.close(m::OIDNDenoiser) = release!(m)

function (m::OIDNDenoiser)(image, albedo_image, normal_image, clean_aux=false; progress=identity)
    color = RunnerAPI.planar_rgb(image)
    albedo = RunnerAPI.planar_rgb(albedo_image)
    normal = 2f0 .* RunnerAPI.planar_rgb(normal_image) .- 1f0
    return RunnerAPI.color_image(denoise(m, color; albedo, normal, clean_aux))
end
