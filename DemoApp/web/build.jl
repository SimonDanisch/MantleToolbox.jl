module WebDemos

using Mantle, PNGFiles
using SHA: sha256
import Bonito, JSON3, Tar, Whisk
include("page.jl")
using .WebDemoPage: Demo, export_page
include("demos.jl")

gzip(bytes) = Bonito.CodecZlib.transcode(Bonito.CodecZlib.GzipCompressor, bytes)

"""What a card shows before a run: a frame as `input.png`, a question and its reply as `sample.json`."""
saveposter(dir, frame::AbstractMatrix) = PNGFiles.save(joinpath(dir, "input.png"), permutedims(frame))
saveposter(dir, text::NamedTuple{(:question, :reply)}) = open(io -> JSON3.write(io, text), joinpath(dir, "sample.json"), "w")

"""Files of the model that the page loads next to the graph: a text model's tokenizer tables."""
publish(dir, model) = nothing
publish(dir, m::TextModel) = write(joinpath(dir, "tokenizer.json.gz"), gzip(codeunits(m.tables)))

"""
Write the sizes of the export's data files in `dir` to `sizes.json`: what the page tells a
visitor they download, also when the files are served from elsewhere (`files`, see `page.jl`).
"""
function savesizes(dir)
    data = joinpath(dir, "data")
    sizes = Dict("data/" * f => filesize(joinpath(data, f)) for f in readdir(data))
    open(io -> JSON3.write(io, sizes), joinpath(dir, "sizes.json"), "w")
end

"""
    export_demo(root, spec)

Export the graph of `spec`, one of [`demos`](@ref), to `root/<id>` with its poster
(see [`saveposter`](@ref)). Each demo gets a device of its own, so its export holds
only its own memory. `graph.js` and its executor go to `root`, shared by all.
"""
function export_demo(root, spec)
    dir = joinpath(root, spec.demo.id)
    rm(dir; recursive = true, force = true)
    sample = spec.sample()
    export_bake(dir, spec, sample; poster = true)
    if spec.demo.id in ("depth", "sam2")
        # A browser can expose half shaders without exposing matrix or subgroup operations.
        export_bake(dir, spec, sample; name = "portable", portable_compute = true,
                    features = ["shader-f16"], max_heap_size = 128 << 20)
        index = JSON3.read(read(joinpath(dir, "graph.json")))
        portable = only(filter(b -> b.file == "bakes/portable.json", index.bakes))
        all(==("shader-f16"), portable.requirements.features) ||
            error("The portable $(spec.demo.id) bake needs features beyond shader-f16")
    end
    savesizes(dir)
    for script in ("graph.js", "executor.js")
        mv(joinpath(dir, script), joinpath(root, script); force = true)
    end
    return dir
end

function export_bake(dir, spec, sample; name = nothing, poster = false, device_options...)
    device = Mantle.webgpudevice(; show = false, device_options...)
    try
        model = spec.load(device)
        g = spec.graph(model, sample)
        # Before the poster: a run leaves its scratch memory in the heap the export downloads.
        Mantle.export!(dir, g.plan; inputs = g.inputs, outputs = g.outputs, name)
        if poster
            publish(dir, model)
            saveposter(dir, spec.poster(model, g, sample))
        end
    finally
        Mantle.retire!(device)
    end
end

"""
    export_tokenizer(root, tables)

Compile `tokenizer.jl` with Whisk to `root/tokenizer`: `tokenizer.wasm.gz` and the
`whisk.mjs` that loads it. The warm-up runs it on the `tokenizer.json` at `tables`.
"""
function export_tokenizer(root, tables)
    dir = mkpath(joinpath(root, "tokenizer"))
    work = mktempdir(root)
    warmup = """
    json = read($(repr(tables)))
    GC.@preserve json tokenizer_load(pointer(json), length(json))
    for question in ("What causes a rainbow?", "Ünïcödé café, 日本語 😀\\n\\tx = [1, 2]")
        bytes = Vector{UInt8}(question)
        n = GC.@preserve bytes tokenizer_prompt(pointer(bytes), length(bytes))
        ids = copy(unsafe_wrap(Array, tokenizer_ids(), n))
        m = GC.@preserve ids tokenizer_decode(pointer(ids), length(ids))
        String(copy(unsafe_wrap(Array, tokenizer_text(), m)))
    end
    """
    try
        wasm = Whisk.build(joinpath(@__DIR__, "tokenizer.jl"), work; warmup,
                           exports = ["tokenizer_load", "tokenizer_prompt", "tokenizer_ids", "tokenizer_decode",
                                      "tokenizer_text", "malloc", "free"])
        write(joinpath(dir, "tokenizer.wasm.gz"), gzip(read(wasm)))
        cp(joinpath(work, "whisk.mjs"), joinpath(dir, "whisk.mjs"); force = true)
    finally
        rm(work; recursive = true)
    end
    return dir
end

"""
    build(output; selected = nothing, data...)

Export the demos with ids in `selected` (all by default) to the folder `output` and write
the page for all demos exported there. Serve `output` over HTTP and open it in a browser
with WebGPU. `data` names what the demos that need data from elsewhere read, as keywords
of [`demos`](@ref): `sam2_export`, `breeze_volume`, `maelstrom_frame`, `maelstrom_chop`
and `bonsai_files`.
"""
function build(output; selected = nothing, data...)
    root = mkpath(abspath(output))
    available = demos(; data...)
    selected === nothing && (selected = [spec.demo.id for spec in available])
    specs = filter(spec -> spec.demo.id in selected, available)
    length(specs) == length(selected) ||
        throw(ArgumentError("Unknown demo in $selected; the demos are $(join((s.demo.id for s in available), ", "))"))
    any(spec -> spec.demo.kind == "text", specs) && export_tokenizer(root, joinpath(qwen_checkpoint(), "tokenizer.json"))
    foreach(spec -> export_demo(root, spec), specs)
    return export_page(root, [spec.demo for spec in available if isfile(joinpath(root, spec.demo.id, "graph.json"))])
end

"""
    pack(root, dest)

Pack the site at `root` for the Pages workflow to `dest`: a tarball per demo folder, and
`site.tar` with what they share (`graph.js`, its executor, the tokenizer and `demos.json`).
A demo whose data files are served from elsewhere (its `files` option) is packed without them.
Their SHA-256 sums go to `site.sha256` next to this file; the workflow checks the release
assets against it and writes the page around them (see `page.jl`).
"""
function pack(root, dest)
    mkpath(dest)
    cards = JSON3.read(read(joinpath(root, "demos.json")))
    shared = filter(in(("graph.js", "executor.js", "demos.json", "tokenizer")), readdir(root))
    elsewhere = [joinpath(root, String(c.id), "data") for c in cards if haskey(c.options, :files)]
    sums = String[]
    for (name, entries) in [[String(c.id) => [String(c.id)] for c in cards]; "site" => shared]
        tarball = joinpath(dest, name * ".tar")
        keep = [joinpath(root, e) for e in entries]
        within(path, dir) = path == dir || startswith(path, dir * "/")
        Tar.create(path -> any(k -> within(path, k), keep) && !any(d -> within(path, d), elsewhere), root, tarball)
        push!(sums, bytes2hex(open(sha256, tarball)) * "  " * basename(tarball))
    end
    write(joinpath(@__DIR__, "site.sha256"), join(sums, "\n") * "\n")
    return dest
end

"""
    main(args)

The command line: `build.jl [--sam2-export DIR] [--breeze-volume FILE] [--maelstrom-frame DIR
--maelstrom-chop FILE] [--bonsai-files URL] OUTPUT [DEMO...]` (see [`build`](@ref)).
"""
function main(args)
    data = Dict{Symbol, String}()
    while !isempty(args) && startswith(first(args), "--")
        data[Symbol(replace(popfirst!(args)[3:end], "-" => "_"))] = popfirst!(args)
    end
    isempty(args) && error("Usage: julia --project=. DemoApp/web/build.jl [--sam2-export DIR] [--breeze-volume FILE] [--maelstrom-frame DIR --maelstrom-chop FILE] [--bonsai-files URL] OUTPUT [DEMO...]")
    output = popfirst!(args)
    return build(output; selected = isempty(args) ? nothing : args, data...)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    WebDemos.main(copy(ARGS))
end
