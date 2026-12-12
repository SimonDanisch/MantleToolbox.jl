import BonsaiRunner as BR
import Mantle
isdefined(@__MODULE__, :QwenToolOutput) || include("qwen_chat_tools.jl")

function MantleChat.load_model(::Val{Symbol("bonsai-27b")}, config)
    isnothing(config.device) && return BR.Bonsai2(context=config.context)
    return BR.Bonsai2(device=Mantle.Device(config.device), context=config.context)
end

MantleChat.start_session(model::BR.Bonsai2, config) = BR.session(model)
MantleChat.end_token(model::BR.Bonsai2) = model.tokenizer.eos
MantleChat.decode_text(model::BR.Bonsai2, ids) = BR.decode(model.tokenizer, ids)
MantleChat.advance!(s::BR.BonsaiSession, ids::AbstractVector) = BR._greedy(s, BR.prefill!(s, ids))
MantleChat.advance!(s::BR.BonsaiSession, id::Integer) = BR._greedy(s, BR.step!(s, id))

function MantleChat.reset_session!(s::BR.BonsaiSession)
    BR.KernelAbstractions.synchronize(s.model.backend)
    for buffers in values(s.recurrent), buffer in buffers
        fill!(buffer, zero(eltype(buffer)))
    end
    s.position = 0
    return nothing
end

function MantleChat.prompt_ids(model::BR.Bonsai2, messages)
    normalized = map(messages) do message
        role, text = String(message.role), String(message.content)
        role == "developer" && (role = "system")
        if role == "assistant" && !startswith(text, "<think>")
            text = "<think>\n\n</think>\n\n" * text
        end
        role => text
    end
    return BR.encode(model.tokenizer, BR.chatprompt(normalized; thinking=false))
end

function MantleChat.chat_prompt(model::BR.Bonsai2, request)
    tools = get(request, :tools, ())
    messages = request.messages
    if isempty(tools) && !any(m -> m.role == "tool" || !isempty(get(m, :tool_calls, ())), messages)
        return (; ids=MantleChat.prompt_ids(model, messages), format=nothing)
    end
    turns = QwenTools.Message[]
    for message in messages
        role = message.role == "developer" ? "system" : String(message.role)
        content = String(message.content)
        if role == "system" && !isempty(turns)
            first(turns).role == "system" ||
                throw(ArgumentError("System and developer messages must precede user messages"))
            turns[1] = QwenTools.Message("system", first(turns).content * "\n\n" * content)
            continue
        end
        calls = QwenTools.Call[]
        for call in get(message, :tool_calls, ())
            args = Pair{String,String}[]
            for (name, value) in pairs(call.function.arguments)
                occursin(r"[<>\r\n]", String(name)) &&
                    throw(ArgumentError("Invalid function parameter name"))
                push!(args, String(name) => (value isa AbstractString ? value : JSON3.write(value)))
            end
            push!(calls, QwenTools.Call(String(call.function.name), args))
        end
        push!(turns, QwenTools.Message(role, content, nothing, calls))
    end
    ids = Int[]
    tokenizer = model.tokenizer
    frame(parts...) = append!(ids, BR.encode(tokenizer, join(parts)))
    data(text) = BR._encodeordinary!(ids, tokenizer, text, false)
    QwenTools.render!(frame, data, turns; tools, thinking=false)
    return (; ids, format=qwen_tool_output(tokenizer, tools))
end
