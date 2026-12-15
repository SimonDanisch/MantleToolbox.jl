"""
The application-facing contract for MantleToolbox runners. Images use Julia's
image-file layout (rows, columns). Runner adapters handle model tensor layouts.
"""
module RunnerAPI

using TOML
using UUIDs: UUID
using ColorTypes: RGB, RGBA, red, green, blue
using FixedPointNumbers: N0f8
import Mantle

export Text, Chat, Image, Audio, Video, Points, Mask, Mesh, Regions, Embedding
export Many, Optional, Scalar, Choice, Toggle
export Message, PromptPoint, AudioResult, MeshResult, Clip, discover
export PartialText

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
