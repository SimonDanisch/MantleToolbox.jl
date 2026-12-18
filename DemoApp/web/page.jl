module WebDemoPage

using Bonito
using JSON3
using SHA: sha256
const D = Bonito.DOM

"""
    Demo(id, title, detail; kind = "image", options = Dict())

A card of the page. Its graph is the export in the folder `id` of the site, and
`kind` says how the player drives it (with `options["files"]`, the URL of the export's
data files when they are not next to it): `"image"` runs the graph on the card's
image and shows its `pixels`; `"segment"` encodes the image once and decodes the
points a visitor clicks, showing the `overlay`; `"orbit"` renders progressively
from a camera the visitor moves; `"text"` answers the visitor's question, with
the tokenizer compiled to WebAssembly. `options` go to the player as JSON; an
orbit card reads its first view from them (`eye`, `target`, `up`, `fov`) and the box
its camera stays out of (`outside`, low and high corner).
"""
struct Demo
    id::String
    title::String
    detail::String
    kind::String
    options::Dict{String, Any}
end
Demo(id, title, detail; kind::AbstractString = "image", options = Dict{String, Any}()) =
    Demo(id, title, detail, kind, options)

"""The bake of the export of `demo` the page describes: its first."""
function bake(root, demo::Demo)
    dir = joinpath(root, demo.id)
    index = JSON3.read(read(joinpath(dir, "graph.json")))
    return JSON3.read(read(joinpath(dir, first(index.bakes).file)))
end

"""Files of the site a card of `kind` loads besides its graph."""
kindfiles(kind, root, demo) = kindfiles(Val(Symbol(kind)), root, demo)
kindfiles(::Val, root, demo) = String[]
kindfiles(::Val{:text}, root, demo) =
    [joinpath(root, "tokenizer", "tokenizer.wasm.gz"), joinpath(root, demo.id, "tokenizer.json.gz")]

"""What a visitor downloads and the GPU memory the graph holds, from its export."""
function resources(root, demo::Demo)
    dir = joinpath(root, demo.id)
    b = bake(root, demo)
    files = String[]
    for part in b.data
        haskey(part, :file) && push!(files, part.file)
    end
    for buffer in b.buffers
        data = get(buffer, :data, nothing)
        data === nothing || push!(files, data[Symbol("\$file")])
    end
    sizes = isfile(joinpath(dir, "sizes.json")) ? JSON3.read(read(joinpath(dir, "sizes.json")), Dict{String, Int}) : Dict{String, Int}()
    datasize(f) = isfile(joinpath(dir, f)) ? filesize(joinpath(dir, f)) : sizes[f]
    download = sum(datasize, unique(files); init = 0) +
               sum(p -> filesize(joinpath(dir, p.shader)), b.pipelines; init = 0) +
               sum(filesize, kindfiles(demo.kind, root, demo); init = 0)
    references = sum(part -> get(part, :size, 0), (p for p in b.data if haskey(p, :source)); init = 0)
    heap = sum(b.heaps.sizes; init = 0)
    mib(bytes) = bytes >= 1 << 30 ? "$(round(bytes / 2^30; digits = 2)) GiB" : "$(max(1, round(Int, bytes / 2^20))) MiB"
    return "≈ $(mib(download + references)) first-run download · $(mib(heap)) GPU memory"
end

"""The sample input of `demo`, with a digest so that a new build is not served from a stale cache."""
function poster(root, demo::Demo)
    file = joinpath(demo.id, "input.png")
    return file * "?v=" * first(bytes2hex(open(sha256, joinpath(root, file))), 12)
end

"""The controls of a card of `kind`, after Start and the image upload."""
controls(kind) = controls(Val(Symbol(kind)))
controls(::Val{:image}) = (D.button("Show input"; type = "button", hidden = true, Symbol("data-compare") => ""),)
controls(::Val{:segment}) = (
    D.label("Mask ", D.select((D.option(i == 0 ? "Best" : string(i); value = string(i)) for i in 0:3)...;
                              Symbol("data-mask") => ""); class = "mask-picker"),
    D.label(D.input(; type = "checkbox", Symbol("data-negative-point") => ""), "Exclude"),
    D.button("Undo point"; type = "button", disabled = true, Symbol("data-undo-point") => ""),
    D.button("Clear points"; type = "button", disabled = true, Symbol("data-clear-points") => ""))
controls(::Val{:orbit}) = (D.button("Reset view"; type = "button", disabled = true, Symbol("data-camera-reset") => ""),)
controls(::Val{:text}) = (D.button("Ask"; type = "button", disabled = true, Symbol("data-ask") => ""),)

"""The pixels of a card's frame: the graph's `image` input, or its `pixels` output."""
function framedims(b)
    for slot in Iterators.flatten((b.inputs, b.outputs))
        slot.name in ("image", "pixels") && return slot.dims
    end
    throw(ArgumentError("the graph has no `image` input and no `pixels` output"))
end

imageclass(kind) = kind == "image" ? "image" : "image $kind"

"""The file input of a card whose graph reads an image."""
upload(kind) = kind in ("image", "segment") ? (D.label("Your image", D.input(; type = "file", accept = "image/*"); class = "upload"),) : ()

"""
    view(kind, root, demo) -> (dom, attributes)

What a card of `kind` shows, and the attributes the player reads it with: a frame
for the image kinds, its pixel size in `data-width` and `data-height`; for text, the
question and the sample reply of `sample.json`.
"""
view(kind, root, demo) = view(Val(Symbol(kind)), root, demo)
function view(::Val, root, demo)
    width, height = framedims(bake(root, demo))
    dom = D.div(D.img(; src = poster(root, demo), alt = "$(demo.title) input"),
                D.canvas(; hidden = true, Symbol("aria-label") => "$(demo.title) output");
                class = imageclass(demo.kind))
    return dom, (Symbol("data-width") => string(width), Symbol("data-height") => string(height))
end
function view(::Val{:text}, root, demo)
    sample = JSON3.read(read(joinpath(root, demo.id, "sample.json")))
    dom = D.div(D.label("Question", D.textarea(sample.question; rows = 3, Symbol("data-question") => "")),
                D.div(sample.reply; Symbol("data-text-output") => "", Symbol("data-sample") => "");
                class = "text-demo")
    return dom, ()
end

function card(root, demo::Demo)
    dom, attributes = view(demo.kind, root, demo)
    return D.article(
        D.header(D.h2(demo.title), D.p(demo.detail)),
        dom,
        D.p(resources(root, demo); class = "resources"),
        D.div(D.button("Start"; type = "button", disabled = true, Symbol("data-toggle") => "", Symbol("data-running") => "false"),
              upload(demo.kind)..., controls(demo.kind)...; class = "controls"),
        D.div(D.span(; class = "spinner", hidden = true, Symbol("aria-hidden") => "true"),
              D.p("Ready"; role = "status"); class = "status");
        class = "demo", id = demo.id, Symbol("data-graph") => demo.id * "/", Symbol("data-kind") => demo.kind,
        Symbol("data-options") => JSON3.write(demo.options), attributes...)
end

function page(root, demos)
    title = "MantleToolbox on WebGPU"
    return Bonito.App(; title = "MantleToolbox · WebGPU demos") do session
        player = Bonito.url(session, Bonito.Asset(joinpath(root, "player.js")))
        style = Bonito.url(session, Bonito.Asset(joinpath(@__DIR__, "style.css")))
        return D.main(
            D.link(; rel = "stylesheet", href = style),
            D.nav(D.a("MantleToolbox on GitHub"; href = "https://github.com/SimonDanisch/MantleToolbox.jl")),
            D.header(D.h1(title), D.p("Run Julia’s models on your device.")),
            D.section((card(root, demo) for demo in demos)...; class = "demos", Symbol("aria-label") => title),
            D.script(""; type = "module", src = player))
    end
end

"""
    export_page(root, demos)

Write `root/index.html` for the demos whose graphs are exported to `root`, and the list of
them to `root/demos.json`. The player imports `graph.js` next to it, so the two are copied
to the root together.
"""
function export_page(root::AbstractString, demos)
    for demo in demos
        isfile(joinpath(root, demo.id, "graph.json")) || error("$(demo.id) has no exported graph in $root")
    end
    cp(joinpath(@__DIR__, "player.js"), joinpath(root, "player.js"); force = true)
    Bonito.export_static(joinpath(root, "index.html"), page(root, demos);
                         asset_server = Bonito.AssetFolder(root, root))
    cards = [(; demo.id, demo.title, demo.detail, demo.kind, demo.options) for demo in demos]
    open(io -> JSON3.write(io, cards), joinpath(root, "demos.json"), "w")
    return root
end

"""
    export_page(root)

Write the page of `root` again, for the demos `root/demos.json` lists, with the player and
style of this checkout. It needs the exports only, not the models.
"""
function export_page(root::AbstractString)
    cards = JSON3.read(read(joinpath(root, "demos.json")))
    demos = [Demo(c.id, c.title, c.detail; c.kind, options = Dict{String, Any}(String(k) => v for (k, v) in c.options))
             for c in cards]
    return export_page(root, demos)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    WebDemoPage.export_page(ARGS[1])
end
