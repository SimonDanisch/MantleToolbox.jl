"""
The application-facing contract for MantleToolbox runners. Images use Julia's
image-file layout (rows, columns). Runner adapters handle model tensor layouts.
"""
module RunnerAPI

using TOML
using UUIDs: UUID
using ColorTypes: RGB, RGBA, red, green, blue
using FixedPointNumbers: N0f8
import GeometryBasics
import Mantle

export Text, Chat, Image, Audio, Video, Points, Mask, Mesh, Regions, Embedding
export Many, Optional, Scalar, Choice, Toggle
export Message, PromptPoint, AudioResult, MeshResult, Clip, discover
export PartialText
public digest, similarity, answers, picture

abstract type Port end

struct Text <: Port
    label::String
end
Text() = Text("Text")

struct Chat <: Port
    label::String
end
Chat() = Chat("Message")

struct Image <: Port
    label::String
end
Image() = Image("Image")

struct Audio <: Port
    label::String
end
Audio() = Audio("Audio")

struct Video <: Port
    label::String
end
Video() = Video("Video")

struct Points <: Port end
struct Mask <: Port end
struct Mesh <: Port end
struct Regions <: Port end
struct Embedding <: Port end

"""An ordered list of inputs, with an explicit range for its length."""
struct Many{P<:Port} <: Port
    item::P
    count::UnitRange{Int}
end

"""An omitted input is passed to the model as `nothing`."""
struct Optional{P<:Port} <: Port
    item::P
end

struct Scalar{T,R<:AbstractRange{T}} <: Port
    label::String
    values::R
    default::T
end
Scalar(label, values::AbstractRange; default=first(values)) =
    Scalar(label, values, convert(eltype(values), default))

struct Choice{T,V} <: Port
    label::String
    values::V
    default::T
end
Choice(label, values::AbstractVector; default=first(values)) =
    Choice(label, values, convert(eltype(values), default))

"""Resolve the available values when constructing a choice widget."""
choicevalues(port::Choice) = choicevalues(port.values)
choicevalues(values::AbstractVector) = values

struct Toggle <: Port
    label::String
    default::Bool
end
Toggle(label) = Toggle(label, false)

const Message = NamedTuple{(:role,:content),Tuple{String,String}}
const PromptPoint = NamedTuple{(:row,:column,:include),Tuple{Float64,Float64,Bool}}

"""The reply generated so far, passed to a text runner's `progress` callback."""
struct PartialText
    text::String
end

struct Clip{F}
    frames::F
    fps::Float64
end

defaultdevice() = Mantle.defaultbackend()

struct AudioResult{S}
    samples::S
    sample_rate::Int
end

struct MeshResult{M}
    mesh::M
    filename::String
end

"""Resize a row-major image for a runner with fixed input dimensions."""
function resize_image(image, height, width)
    size(image) == (height, width) && return image
    rows = round.(Int, range(1, size(image, 1); length=height))
    cols = round.(Int, range(1, size(image, 2); length=width))
    return image[rows, cols]
end

"""Convert an image to a width-first RGB tensor with channels last."""
planar_rgb(img) = Float32[(red, green, blue)[c](RGB(img[y, x]))
                         for x in axes(img, 2), y in axes(img, 1), c in 1:3]

"""Convert a width-first RGB or RGBA tensor in [0, 1] to an image."""
function color_image(tensor)
    a = Array(tensor)
    channels = size(a, 3)
    channels in (3, 4) || throw(ArgumentError("Expected RGB or RGBA pixels"))
    color = channels == 3 ? RGB{N0f8} : RGBA{N0f8}
    return [color(ntuple(c -> clamp(a[x, y, c], 0, 1), channels)...)
            for y in axes(a, 2), x in axes(a, 1)]
end

"""Convert to the channel-first UInt8 RGBA layout used by 3D and Qwen runners."""
rgba8(image) = collect(reinterpret(reshape, UInt8, permutedims(RGBA{N0f8}.(image))))

"""
    digest(port, output) -> Array

What a runner's golden test stores of an `output` of type `port` and compares
with [`similarity`](@ref): a picture's 8-bit `(width, height, channels)` pixels,
the cells of a 64^3 grid over a mesh's bounding cube that its vertices fall in,
a reply's bytes, the pictures of a clip's frames stacked.
"""
digest(::Image, image::AbstractMatrix{<:RGB}) = pixelbytes(RGB{N0f8}.(image))
digest(::Image, image::AbstractMatrix{<:RGBA}) = pixelbytes(RGBA{N0f8}.(image))
digest(::Mesh, result::MeshResult) = meshcells(meshpoints(result.mesh))
digest(::Text, reply::AbstractString) = collect(codeunits(reply))
digest(::Video, clip::Clip) = stack(digest(Image(), frame) for frame in clip.frames)

pixelbytes(image::AbstractMatrix) = permutedims(reinterpret(reshape, UInt8, image), (3, 2, 1))

meshpoints(mesh::NamedTuple{(:vertices, :faces)}) = eachcol(mesh.vertices)
meshpoints(mesh::GeometryBasics.AbstractMesh) = GeometryBasics.coordinates(mesh)

"The sorted linear indices of the cells of an `n`^3 grid over the points' bounding cube that hold a point."
function meshcells(points; n::Integer = 64)
    lo = reduce((a, p) -> min.(a, Float64.(Tuple(p))), points; init = (Inf, Inf, Inf))
    hi = reduce((a, p) -> max.(a, Float64.(Tuple(p))), points; init = (-Inf, -Inf, -Inf))
    side = maximum(hi .- lo)
    centre = (lo .+ hi) ./ 2
    cell(x, c) = clamp(floor(Int, ((x - c) / side + 0.5) * n), 0, n - 1)
    cells = Int32[cell(p[1], centre[1]) + n * cell(p[2], centre[2]) + n^2 * cell(p[3], centre[3]) for p in points]
    return sort!(unique!(cells))
end

"""
    similarity(port, got, want) -> Float64

How close the [`digest`](@ref) `got` of a runner's output is to the stored `want`:
the PSNR in dB for pictures and clips, the intersection over union of the
occupied cells for meshes, and for text the share of `want` that `got`
reproduces before the first byte that differs.
"""
function similarity(::Union{Image,Video}, got::AbstractArray{UInt8}, want::AbstractArray{UInt8})
    size(got) == size(want) || throw(DimensionMismatch("output $(size(got)), stored answer $(size(want))"))
    mse = sum(i -> (Float64(got[i]) - Float64(want[i]))^2, eachindex(got, want)) / length(want)
    return 10 * log10(255^2 / mse)
end
similarity(::Mesh, got::AbstractVector{Int32}, want::AbstractVector{Int32}) =
    length(intersect(got, want)) / length(union(got, want))
function similarity(::Text, got::AbstractVector{UInt8}, want::AbstractVector{UInt8})
    differs = findfirst(i -> i > length(got) || got[i] != want[i], eachindex(want))
    return (differs === nothing ? length(want) : differs - 1) / length(want)
end

"""
    answers(runner::Module, cases, stored; device = defaultdevice()) -> Dict{String,Array}

Load `runner.model(; device)` as DemoApp does, run `cases(model, stored)`, which
returns the model's outputs by name, close the model and return each output's
[`digest`](@ref). A runner's `test/goldencases.jl` defines `cases`; its tests compare
the result with the answers stored next to it and `tools/make_goldens.jl` stores them.
"""
function answers(runner::Module, cases, stored; device = defaultdevice())
    model = runner.model(; device)
    outputs = try
        cases(model, stored)
    finally
        close(model)
    end
    port = runner.outputs()
    return Dict{String,Array}(name => digest(port, output) for (name, output) in outputs)
end

"An 8-bit `(width, height, channels)` picture, as stored by [`digest`](@ref), as the image DemoApp passes."
picture(pixels::AbstractArray{UInt8,3}) = color_image(pixels ./ 255f0)

"""
    discover(project=Base.active_project())

List installed direct dependencies whose package names end in `Runner`.
Read `inputs()` and `outputs()` on the runner module for its typed interface.
"""
function discover(project=Base.active_project())
    entries = Base.PkgId[]
    project === nothing && return entries
    for (name, uuid) in get(TOML.parsefile(project), "deps", Dict())
        endswith(name, "Runner") || continue
        id = Base.PkgId(UUID(uuid), name)
        Base.locate_package(id) === nothing || push!(entries, id)
    end
    return sort!(entries; by=entry -> lowercase(entry.name))
end

end # module
