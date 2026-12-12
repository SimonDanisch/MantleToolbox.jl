using JSON3
include("mantle_chat.jl")

config = JSON3.read(readline())
adapter = if !isnothing(config.adapter)
    String(config.adapter)
elseif config.model == "bonsai-27b"
    joinpath(@__DIR__, "bonsai_chat.jl")
elseif config.model == "qwen4-35b-a3b"
    joinpath(@__DIR__, "qwen4_chat.jl")
else
    error("Unknown model $(config.model); supply a local --adapter")
end
include(adapter)
model = MantleChat.load_model(Val(Symbol(config.model)), config)
MantleChat.serve(model, config)
