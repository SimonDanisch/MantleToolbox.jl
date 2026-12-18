import DNNKernels: RunnerAPI

inputs() = (prompt=RunnerAPI.Text("Prompt"), references=RunnerAPI.Many(RunnerAPI.Image("Reference images"), 0:2))
outputs() = RunnerAPI.Image()
model(; device=RunnerAPI.defaultdevice()) = Resident512(device)

function demo_reference(image)
    h, w = size(image)
    ratio = APP_SIDE / max(h, w)
    height, width = max.(1, round.(Int, ratio .* (h, w)))
    target = clamp.(32 .* cld.((height, width), 32), REF_MIN_SIDE, APP_SIDE)
    pixels = fill(RGB{N0f8}(1, 1, 1), target)
    y, x = (target .- (height, width)) .÷ 2
    pixels[y .+ (1:height), x .+ (1:width)] .= RunnerAPI.resize_image(image, height, width)
    return pixels
end
(runner::Resident512)(prompt::AbstractString, references=(); progress=identity) =
    generate(runner, prompt, demo_reference.(references); progress)

function Base.close(runner::Resident512)
    M.waitidle(runner.dev)
    stages = runner.stages
    foreach(M.free!, (stages.encode_text, stages.denoise))
    close(runner.weights.vae_encoder)
    close(runner.weights.vae_decoder)
    for weights in (runner.weights.encoder, runner.weights.denoiser)
        for weight in values(weights)
            foreach(M.free!, weight isa BLAS.BlockPackedWeights ? weight.arrays : (weight,))
        end
        empty!(weights)
    end
    for input in values(runner.inputs)
        foreach(M.free!, input isa Tuple ? input : (input,))
    end
    return nothing
end
