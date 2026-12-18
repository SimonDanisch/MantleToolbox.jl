# The demos of the page: each one's sample input, its model and the graph the page runs.

using ColorTypes: RGB, RGBA, red, green, blue
using FixedPointNumbers: N0f8
using FileIO: load
using GeometryBasics: Point2f, Point3f, Vec3f
using NeuralLUTRunner, DepthAnythingRunner, UVDocRunner, SAM2Runner, OIDNRunner, Qwen35Runner, BonsaiRunner
import QwenTokenizers
using GPUFiltering: workitem, topixel
import DNNKernels, GeometryBasics, GPUFiltering, Hikari, Mantle

include("hikari_studio.jl")

const MEDIA = joinpath(@__DIR__, "..", "..", "media")

"""
    sample_photo(name; longest = 448)

A photo of the media folder, at most `longest` pixels a side, as a frame in the
layout of a canvas's `ImageData`: `RGBA{N0f8}`, indexed `[x, y]`.
"""
function sample_photo(name; longest = 448)
    photo = load(joinpath(MEDIA, "qwenimage", name * ".jpg"))
    h, w = size(photo)
    scale = min(1, longest / max(h, w))
    rows = round.(Int, range(1, h; length = max(1, round(Int, h * scale))))
    cols = round.(Int, range(1, w; length = max(1, round(Int, w * scale))))
    return permutedims(RGBA{N0f8}.(photo[rows, cols]))
end

"""
    curved_invoice(; width = 768, height = 1024)

An invoice bent like a page lifted off a table, on a dark background, as a frame
indexed `[x, y]`.
"""
function curved_invoice(; width = 768, height = 1024)
    flat = load(joinpath(@__DIR__, "..", "..", "PPDocLayoutRunner", "test", "invoice.png"))
    h, w = size(flat)
    background = RGBA{N0f8}(0.18, 0.20, 0.22, 1)
    return map(CartesianIndices((width, height))) do ij
        x, y = Tuple(ij)
        v = (y - 1) / (height - 1)
        margin = 0.025 + 0.03v
        u = ((x - 1) / (width - 1) - margin) / (1 - 2margin)
        0 <= u <= 1 || return background
        bend = 0.075sinpi(u) + 0.02u
        t = (v - 0.035 - bend) / 0.84
        0 <= t <= 1 || return background
        sy, sx = 1 + (h - 1) * t, 1 + (w - 1) * u
        iy, ix = floor(Int, sy), floor(Int, sx)
        fy, fx = sy - iy, sx - ix
        p00, p01 = flat[iy, ix], flat[iy, min(ix + 1, w)]
        p10, p11 = flat[min(iy + 1, h), ix], flat[min(iy + 1, h), min(ix + 1, w)]
        values = map((red, green, blue)) do channel
            mix(a, b, f) = (1 - f) * Float32(channel(a)) + f * Float32(channel(b))
            (1 - fy) * mix(p00, p01, fx) + fy * mix(p10, p11, fx)
        end
        return RGBA{N0f8}(values..., 1)
    end
end

"""
    sam2(export_dir; res = 512)

SAM 2.1 from an export holding `sam2_encoder.json`, a `sam2_decoder*.json` per
number of points and `weights.safetensors`, loaded on `device`.
"""
function sam2(export_dir, device; res = 512)
    names = ["sam2_encoder"; [splitext(f)[1] for f in readdir(export_dir) if startswith(f, "sam2_decoder") && endswith(f, ".json")]]
    graphs = Dict(n => DNNKernels.loadgraph(joinpath(export_dir, n * ".json")) for n in names)
    weights = DNNKernels.readsafetensors(joinpath(export_dir, "weights.safetensors"))
    return SAM2Runner.SAM2(graphs, weights; device, res, maxpoints = 1)
end

"""
    Shot(scene; eye, target, up = Vec3f(0, 0, 1), fov, max_depth = 24, has_infinite_lights = false,
         sensor = Hikari.PixelSensor(), exposure = 1, outside = nothing, tilesize = 512)

A Hikari scene as an orbit card renders it: `scene(device)` builds it, and the camera
starts at `eye` looking at `target`, with a field of view of `fov` degrees.
`has_infinite_lights` says whether rays that leave the scene see a sky. Paths start in
no medium, so the camera stays out of the box `outside = (lo, hi)` around the scene's
media. The denoiser works on tiles of at most `tilesize` pixels a side.
"""
struct Shot{F, S}
    scene::F
    eye::Point3f
    target::Point3f
    up::Vec3f
    fov::Float32
    max_depth::Int
    has_infinite_lights::Bool
    sensor::S
    exposure::Float32
    outside::Union{Nothing, NTuple{2, Point3f}}
    tilesize::Int
end
function Shot(scene; eye, target, up = Vec3f(0, 0, 1), fov, max_depth = 24, has_infinite_lights = false,
              sensor = Hikari.PixelSensor(), exposure = 1, outside = nothing, tilesize = 512)
    box = outside === nothing ? nothing : map(Point3f, Tuple(outside))
    return Shot(scene, Point3f(eye), Point3f(target), Vec3f(up), Float32(fov), max_depth, has_infinite_lights,
                sensor, Float32(exposure), box, tilesize)
end

"""What the card's camera starts from (`eye`, `target`, `up`, `fov`) and the box it stays out of (`outside`)."""
function options(s::Shot)
    o = Dict{String, Any}("eye" => collect(s.eye), "target" => collect(s.target), "up" => collect(s.up), "fov" => s.fov)
    s.outside === nothing || (o["outside"] = map(collect, s.outside))
    return o
end

"""The studio of the Hikari logo: glass, metal and glowing rock under light panels."""
studio() = Shot(StudioLogo.scene; eye = (0, -12, 5.5), target = (0, 0, 0.9), fov = 30)

"""
    hikari(device, shot; dims = (512, 512))

The scene of `shot` on `device`, with the film of `dims` pixels it renders into, the camera
it starts from, the path tracer and the denoiser. The path tracer's state is built but
nothing is traced, so the device memory holds only what [`hikari_graph`](@ref) starts from.
"""
function hikari(device, shot::Shot; dims = (512, 512))
    scene = shot.scene(device)
    film = Hikari.Film(device, Hikari.Film(Point2f(dims...)))
    camera = Hikari.PerspectiveCamera(shot.eye, shot.target, film; shot.up, shot.fov)
    integrator = Hikari.VolPath(; samples = 1, shot.max_depth, shot.sensor)
    Hikari.prepare!(integrator, scene, film, camera)
    denoiser = OIDNRunner.OIDNDenoiser(; backend = device, precision = Float32, tilesize = min(shot.tilesize, maximum(dims)))
    view = Float32[shot.eye..., shot.target..., shot.up...]
    return (; device, shot, scene, film, camera, integrator, denoiser, view)
end

"""The camera `base` moved to look from `view[1:3]` at `view[4:6]`, with `view[7:9]` up."""
function pose_kernel!(camera, base, view)
    @inbounds begin
        eye = Point3f(view[1], view[2], view[3])
        target = Point3f(view[4], view[5], view[6])
        up = Vec3f(view[7], view[8], view[9])
        camera[1] = Hikari.posed(base, inv(Hikari.look_at(eye, target, up)))
    end
    return nothing
end

"""The film's display image, indexed `[row, column]`, as a frame indexed `[x, y]`."""
function frame_kernel!(pixels, image)
    I, inside = workitem(size(pixels))
    inside || return nothing
    x, y = Tuple(I)
    @inbounds c = image[y, x]
    @inbounds pixels[x, y] = topixel(eltype(pixels), c.r, c.g, c.b, c.alpha)
    return nothing
end

"""
    hikari_graph(s, dims)

Progressive rendering of the scene `s` (see [`hikari`](@ref)) as one graph. A run traces
one sample per pixel and shows the average so far as `pixels`. With `reset` set, it first
moves the camera to `view` (eye, target and up) and starts the average over; with `denoise`
set, it shows the average denoised.
"""
function hikari_graph(s, dims)
    size(s.film.framebuffer) == reverse(dims) || throw(DimensionMismatch("the film is $(reverse(size(s.film.framebuffer))), not $dims"))
    dev = s.device
    view, reset, denoise = Mantle.Buffer(dev, s.view), Mantle.Buffer(dev, Int32[1]), Mantle.Buffer(dev, Int32[0])
    pixels = Mantle.Buffer(dev, RGBA{N0f8}, dims)
    # One array object per buffer in every pass: the graph orders passes by them.
    st = Mantle.storage
    pose, restart, filter, frame = map(st, (view, reset, denoise, pixels))
    (; film, integrator, shot) = s
    camera = integrator.perrun.camera
    g = Mantle.Graph(dev)
    Mantle.repeat!(g, 1, restart) do _
        Mantle.dispatch!(g, pose_kernel!, (camera, s.camera, pose), 1; group = 1, name = "pose camera")
        Hikari.clear!(g, integrator)
        Hikari.launch_single_ray_guides!(g, film, s.scene, camera; shot.has_infinite_lights)
    end
    Hikari.sample_passes!(g, integrator)
    Hikari.finalize_film!(g, integrator, film)
    Mantle.repeat!(g, 1, filter) do _
        OIDNRunner.denoise!(s.denoiser, g, film.framebuffer, film.framebuffer, film.albedo, film.normal; clean_aux = true)
    end
    Hikari.postprocess!(g, film; shot.exposure)
    GPUFiltering.launch!(g, frame_kernel!, (frame, film.postprocess), dims; name = "frame")
    plan = Mantle.Plan(g)
    Mantle.record!(plan)
    return (; plan, inputs = (; view, reset, denoise), outputs = (; pixels), buffers = ())
end

"""
    hikari_poster(g; samples = 16)

The first view of the Hikari graph `g` after `samples` runs, denoised: the frame its card
shows before a run.
"""
function hikari_poster(g; samples = 16)
    st = Mantle.storage
    for k in 1:samples
        copyto!(st(g.inputs.reset), Int32[k == 1])
        copyto!(st(g.inputs.denoise), Int32[k == samples])
        Mantle.run!(g.plan)
    end
    copyto!(st(g.inputs.reset), Int32[0])
    copyto!(st(g.inputs.denoise), Int32[0])
    return Array(st(g.outputs.pixels))
end

include("hikari_breeze.jl")
include("hikari_maelstrom.jl")

"""
    TextModel(network, tokenizer, tables)

A text demo's model on its device: the `network`, its `tokenizer`, and the text of the
`tokenizer.json` that the page's tokenizer loads (`tables`).
"""
struct TextModel{N, T}
    network::N
    tokenizer::T
    tables::String
end

"""The checkpoint of Qwen35Runner: its packed weights and its `tokenizer.json`."""
qwen_checkpoint() = DNNKernels.artifactdir(Qwen35Runner, "qwen35-08b-q4k")

"""Qwen3.5 0.8B on `device`."""
function qwen(device)
    path = qwen_checkpoint()
    return TextModel(Qwen35Runner.packed_model(path, device), Qwen35Runner.QwenText.Tokenizer(path),
                     read(joinpath(path, "tokenizer.json"), String))
end

"""
    tokenizerjson(file) -> String

The tokenizer tables of the GGUF `file` as a `tokenizer.json`, which `QwenTokenizer`
reads: its special tokens, those whose type is not 1, are added tokens.
"""
function tokenizerjson(file)
    md = file.metadata
    tokens, types = String.(md["tokenizer.ggml.tokens"]), Int.(md["tokenizer.ggml.token_type"])
    vocab = Dict(t => i - 1 for (i, t) in enumerate(tokens) if types[i] == 1)
    added = [(; id = i - 1, content = t, special = true) for (i, t) in enumerate(tokens) if types[i] != 1]
    model = (; type = "BPE", vocab, merges = String.(md["tokenizer.ggml.merges"]))
    return JSON3.write((; model, normalizer = (; type = "NFC"), added_tokens = added))
end

"""Bonsai 2 27B on `device`, in a context of `context` tokens."""
function bonsai(device; context = 256)
    network = BonsaiRunner.Bonsai2(; device, context, progress = false)
    return TextModel(network, network.tokenizer, tokenizerjson(network.file))
end

"""
    reply(m, g, question) -> String

The reply of the conversation graph `g` of `m` (see `Qwen35Runner.graph`) to `question`,
run in Julia the way the page runs it, with the tokenizer the page loads.
"""
function reply(m::TextModel, g, question::AbstractString)
    st = Mantle.storage
    tokenizer = QwenTokenizers.QwenTokenizer(JSON3.read(m.tables))
    ids = QwenTokenizers.encode(tokenizer, QwenTokenizers.chatprompt([(; role = "user", content = question)]))
    tokens = zeros(Int32, length(st(g.inputs.tokens)))
    tokens[eachindex(ids)] .= ids
    copyto!(st(g.inputs.tokens), tokens)
    copyto!(st(g.inputs.count), Int32[length(ids)])
    copyto!(st(g.inputs.reset), Int32[1])
    Mantle.run!(g.plan)
    copyto!(st(g.inputs.reset), Int32[0])
    while only(Array(st(g.outputs.running))) != 0
        Mantle.run!(g.plan)
    end
    position = only(Array(st(g.outputs.position)))
    return QwenTokenizers.decode(tokenizer, Array(st(g.outputs.predictions))[length(ids):position])
end

"""
    spec(demo; sample, load, graph, poster = (model, g, sample) -> sample)

A demo of the page: `sample()` is the input a run starts from (a frame, or a question),
`load(device)` the model and `graph(model, sample)` the graph exported for the page.
`poster(model, g, sample)` is what the card shows before a run, by default the sample.
"""
spec(demo::Demo; sample, load, graph, poster = (model, g, sample) -> sample) = (; demo, sample, load, graph, poster)

"""The graph of a runner's `graph(model, dims)` for a frame like `frame`."""
framegraph(graph) = (model, frame) -> graph(model, size(frame))

"""
    orbit(id, title, detail, shot)

The card of an orbit demo that renders `shot` (see [`Shot`](@ref)).
"""
orbit(id, title, detail, shot::Shot) =
    spec(Demo(id, title, detail; kind = "orbit", options = options(shot));
         sample = () -> fill(RGBA{N0f8}(0, 0, 0, 1), 512, 512), load = device -> hikari(device, shot),
         graph = framegraph(hikari_graph), poster = (model, g, frame) -> hikari_poster(g))

"""
    demos(; sam2_export = nothing, breeze_volume = nothing, maelstrom_frame = nothing, maelstrom_chop = nothing,
          bonsai_files = nothing)

The demos of the page (see [`spec`](@ref)). Those that need data from elsewhere are
among them when it is given: SAM 2.1 with `sam2_export` (see [`sam2`](@ref)), the
BOMEX clouds with `breeze_volume` (see [`breeze`](@ref)) and the whirlpool with
`maelstrom_frame` and `maelstrom_chop` (see [`maelstrom`](@ref)). Bonsai 2 27B is
among them with `bonsai_files`, the URL its export's data files are served from:
they are about 6 GB, more than a Pages site holds.
"""
function demos(; sam2_export = nothing, breeze_volume = nothing, maelstrom_frame = nothing, maelstrom_chop = nothing,
               bonsai_files = nothing)
    specs = [
        orbit("hikari", "Hikari", "Path trace glass, metal and neon, denoised with OIDN. Drag to orbit, right-drag to pan, scroll to zoom.",
              studio()),
        spec(Demo("neurallut", "Neural LUT", "Predict a color grade from the image.");
             sample = () -> sample_photo("fox"),
             load = device -> NeuralLUTRunner.neurallut(; backend = device),
             graph = framegraph(NeuralLUTRunner.graph)),
        spec(Demo("depth", "Depth Anything V2", "Estimate relative depth from a single photo.");
             sample = () -> sample_photo("harbor"),
             load = device -> DepthAnythingRunner.depthanything(; backend = device),
             graph = framegraph(DepthAnythingRunner.graph)),
        spec(Demo("uvdoc", "UVDoc", "Straighten a photo of a curved page.");
             sample = curved_invoice,
             load = device -> UVDocRunner.uvdoc(; backend = device),
             graph = framegraph(UVDocRunner.graph)),
        spec(Demo("qwen", "Qwen3.5 0.8B", "Answer a question with a small language model, greedily, in a context of 256 tokens."; kind = "text");
             sample = () -> "What causes a rainbow?",
             load = qwen,
             graph = (m, question) -> Qwen35Runner.graph(m.network, m.tokenizer),
             poster = (m, g, question) -> (; question, reply = reply(m, g, question))),
    ]
    sam2_export === nothing || push!(specs,
        spec(Demo("sam2", "SAM 2.1", "Click the object to select, Exclude or Shift-click to leave parts out."; kind = "segment");
             sample = () -> sample_photo("fox"; longest = 512),
             load = device -> sam2(sam2_export, device),
             graph = framegraph(SAM2Runner.graph)))
    bonsai_files === nothing || push!(specs,
        spec(Demo("bonsai", "Bonsai 2 27B", "Answer a question with Prism's ternary 27B model, greedily, in a context of 256 tokens. Needs a GPU with 8 GB of memory.";
                  kind = "text", options = Dict{String, Any}("files" => bonsai_files));
             sample = () -> "What causes a rainbow?",
             load = bonsai,
             graph = (m, question) -> BonsaiRunner.graph(m.network),
             poster = (m, g, question) -> (; question, reply = reply(m, g, question))))
    breeze_volume === nothing || push!(specs,
        orbit("hikari-breeze", "Breeze · BOMEX clouds", "Path trace sunlight scattering through the cloud field of the BOMEX atmospheric simulation.",
              breeze(breeze_volume)))
    (maelstrom_frame === nothing) == (maelstrom_chop === nothing) ||
        throw(ArgumentError("give both maelstrom_frame and maelstrom_chop, or neither"))
    maelstrom_frame === nothing || push!(specs,
        orbit("hikari-maelstrom", "Maelstrom", "Path trace a whirlpool simulated with Maelstrom.jl, from its NanoVDB water surface, foam and spray.",
              maelstrom(maelstrom_frame, maelstrom_chop)))
    return specs
end
