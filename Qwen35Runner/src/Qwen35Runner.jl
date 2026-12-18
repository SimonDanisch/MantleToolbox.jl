module Qwen35Runner

using JSON3
import DNNKernels as DK
import DNNKernels: RunnerAPI
import Mantle
import KernelInterface as KI

include("qwen35.jl")
include("qwen_text.jl")

const Qwen = Qwen35Experiment
const CONTEXT = 256

include("graph.jl")

inputs() = (messages=RunnerAPI.Chat(), max_tokens=RunnerAPI.Scalar("Max new tokens", 1:128; default=128))
outputs() = RunnerAPI.Text("Reply")

struct QwenChat{S}
    session::S
    tokenizer::QwenText.Tokenizer
end

function packed_model(path, device)
    metadata = JSON3.read(read(joinpath(path, "portable.json"), String))
    metadata.version == 1 && metadata.endian_bom == Int(Base.ENDIAN_BOM) ||
        error("Unsupported Qwen3.5 weight format")
    config = JSON3.read(read(joinpath(path, "config.json"), String)).text_config
    directory = joinpath(path, "cache")
    index = JSON3.read(read(joinpath(directory, "index.json"), String))
    index.version == DK.QUANTCACHE_VERSION && index.scheme == "qwen35_native_v1" ||
        error("Unsupported Qwen3.5 quantization cache format")
    cache = DK.QuantCache(directory, :qwen35_native_v1)
    network = Qwen.Model(device, config, Dict{String,Any}(), Any[], :q4k)
    try
        open(joinpath(path, "residual.f32")) do io
            for record in metadata.records
                name = String(record.name)
                # The original embedding and head are tied. Use one packed
                # Q6_K tensor for both, as in the WebGPU capture.
                name == "embed_tokens.weight" && continue
                if record.kind == "cache"
                    network.weights[name] = Qwen.QwenWeightCache.load_owned!(device, cache, name, network.owned)
                else
                    seek(io, Int(record.offset))
                    data = read!(io, Array{Float32}(undef, Tuple(Int.(record.dims))))
                    buffer = Mantle.Buffer(device, data)
                    push!(network.owned, buffer)
                    network.weights[name] = record.kind == "dense" ?
                        Qwen.DenseWeight(buffer, Int(record.m), Int(record.k)) : buffer
                end
            end
        end
        network.weights["embed_tokens.weight"] = network.weights["lm_head"]
        return network
    catch
        close(network)
        rethrow()
    finally
        DK.closecache!(cache)
    end
end

function model(; device=RunnerAPI.defaultdevice())
    path = DK.artifactdir(@__MODULE__, "qwen35-08b-q4k")
    tokenizer = QwenText.Tokenizer(path)
    network = packed_model(path, Mantle.todevice(device))
    try
        return QwenChat(Qwen.session(network; capacity=CONTEXT, kv_type=Float16), tokenizer)
    catch
        close(network)
        rethrow()
    end
end

function (chat::QwenChat)(messages, max_tokens=128; progress=identity)
    state, tokenizer = chat.session, chat.tokenizer
    ids = QwenText.chat_ids(tokenizer, messages)
    remaining = state.capacity - length(ids)
    remaining > 0 || throw(ArgumentError("The conversation reaches the 256-token context limit"))
    for pair in values(state.recurrent), array in pair
        fill!(array, 0)
    end
    state.position = 0
    Qwen.prefill!(state, ids)
    limit = min(Int(max_tokens), remaining)
    tokens = Int[]
    for i in 1:limit
        token = Qwen.greedy(state)
        token in QwenText.stops(tokenizer) && break
        push!(tokens, token)
        if i % 4 == 0
            progress(RunnerAPI.PartialText(QwenText.decode(tokenizer, tokens)))
        end
        i < limit && Qwen.step!(state, token)
    end
    return QwenText.decode(tokenizer, tokens)
end

function Base.close(chat::QwenChat)
    try
        close(chat.session)
    finally
        close(chat.session.model)
    end
    return nothing
end

end
