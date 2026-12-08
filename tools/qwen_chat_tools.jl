using JSON3
import BonsaiRunner as BR
include("small_llm/qwen_tools.jl")

const TOOL_START = "<tool_call>"
const TOOL_END = "</tool_call>"
const TOOL_BLOCK = r"<tool_call>.*?</tool_call>"s

struct QwenToolOutput{T}
    definitions::T
    open_token::Int
    close_token::Int
end

function qwen_tool_output(tokenizer, tools)
    isempty(tools) && return nothing
    definitions = Dict(String(tool.function.name) => tool.function for tool in tools)
    vocab = tokenizer.strtotoken
    return QwenToolOutput(definitions, vocab[TOOL_START], vocab[TOOL_END])
end

function MantleChat.decode_output(model, ids, format::QwenToolOutput)
    tokenizer = model.tokenizer
    visible = filter(id -> tokenizer.types[id+1] == 1 ||
                           id == format.open_token || id == format.close_token, ids)
    return BR.decode(tokenizer, visible; skipspecial=false)
end

function MantleChat.visible_text(::QwenToolOutput, text; final=false)
    marker = findfirst(TOOL_START, text)
    marker !== nothing && return SubString(text, 1, prevind(text, first(marker)))
    if !final
        for n in (length(TOOL_START)-1):-1:1
            endswith(text, first(TOOL_START, n)) && return chop(text; tail=n)
        end
    end
    return text
end

function tool_value(value, schema)
    kind = isnothing(schema) ? nothing : get(schema, :type, nothing)
    kind == "string" && return value
    try
        return JSON3.read(value)
    catch err
        err isa ArgumentError || rethrow()
        kind === nothing && return value
        throw(ArgumentError("The model produced a non-JSON value for a $kind parameter"))
    end
end

function MantleChat.output_tool_calls(format::QwenToolOutput, text)
    marker = findfirst(TOOL_START, text)
    marker === nothing && return ()
    blocks = SubString(text, first(marker))
    isempty(strip(replace(blocks, TOOL_BLOCK => ""))) ||
        throw(ArgumentError("The model produced an incomplete or malformed tool call"))
    return map(collect(eachmatch(TOOL_BLOCK, blocks))) do match
        call = QwenTools.parsecall(match.match)
        call isa QwenTools.Call || throw(ArgumentError("Invalid tool call: $call"))
        tool = get(format.definitions, call.name, nothing)
        tool === nothing && throw(ArgumentError("The model called an unavailable function"))
        parameters = get(tool, :parameters, nothing)
        properties = parameters === nothing ? nothing : get(parameters, :properties, nothing)
        arguments = Dict{String,Any}()
        for (name, value) in call.arguments
            haskey(arguments, name) && throw(ArgumentError("The model repeated a function parameter"))
            schema = properties === nothing ? nothing : get(properties, Symbol(name), nothing)
            arguments[name] = tool_value(value, schema)
        end
        return (; call.name, arguments)
    end
end
