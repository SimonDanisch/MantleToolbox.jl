# Store a runner's golden answers: run its test/goldencases.jl through the uniform API
# and write the digest of each output into test/golden.safetensors as `answer_<case>`,
# next to the inputs (`input_*`) and PyTorch references (`reference_*`) already there.
#
#   include("tools/make_goldens.jl")
#   using FluxKleinRunner
#   makegolden(FluxKleinRunner; device = Mantle.defaultdevice!("NVIDIA"))
#
# The answers in the repository come from the RTX 4000 Ada.

using DNNKernels, Mantle, Random
using DNNKernels: RunnerAPI, readsafetensors
import JSON3

const SAFETENSORS_DTYPES = Dict(UInt8 => "U8", Float16 => "F16", Float32 => "F32", Int32 => "I32", Int64 => "I64")

"Write `tensors` so that `readsafetensors` gives them back with the same Julia dims."
function writesafetensors(path, tensors::AbstractDict{String})
    names = sort!(collect(keys(tensors)))
    header = Dict{String,Any}()
    offset = 0
    for name in names
        a = tensors[name]
        header[name] = Dict("dtype" => SAFETENSORS_DTYPES[eltype(a)], "shape" => collect(reverse(size(a))),
                            "data_offsets" => [offset, offset + sizeof(a)])
        offset += sizeof(a)
    end
    json = JSON3.write(header)
    json *= repeat(" ", mod(-ncodeunits(json), 8))
    open(path, "w") do io
        write(io, UInt64(ncodeunits(json)))
        write(io, json)
        foreach(name -> write(io, tensors[name]), names)
    end
    return path
end

goldenpath(runner::Module) = joinpath(pkgdir(runner), "test", "golden.safetensors")
storedgolden(runner::Module) =
    isfile(goldenpath(runner)) ? Dict{String,Any}(readsafetensors(goldenpath(runner))) : Dict{String,Any}()

"Add `entries` (e.g. `\"input_fox\" => pixels`) to the runner's golden file."
function addgolden!(runner::Module, entries::Pair{String}...)
    stored = storedgolden(runner)
    foreach(((k, v),) -> stored[k] = v, entries)
    return writesafetensors(goldenpath(runner), stored)
end

"Run the runner's golden cases and store their digests as its answers."
function makegolden(runner::Module; device = Mantle.defaultbackend())
    Base.include(Main, joinpath(pkgdir(runner), "test", "goldencases.jl"))
    stored = storedgolden(runner)
    # The include defined methods in a newer world than this call runs in.
    cases = Base.invokelatest(getfield, Main, :goldencases)
    got = Base.invokelatest(RunnerAPI.answers, runner, cases, stored; device)
    addgolden!(runner, ("answer_$case" => digest for (case, digest) in got)...)
    return got
end
