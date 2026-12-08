import BonsaiRunner as BR
import Mantle
using JSON3
include("small_llm/qwen4.jl")
isdefined(@__MODULE__, :QwenToolOutput) || include("qwen_chat_tools.jl")

function MantleChat.load_model(::Val{Symbol("qwen4-35b-a3b")}, config)
    isempty(config.gguf) && throw(ArgumentError("Supply the Qwen4 checkpoint shards with --gguf"))
    paths = sort!(String.(config.gguf))
    model = if isempty(config.placement)
        device = isnothing(config.device) ? Mantle.Device() : Mantle.Device(config.device)
        Qwen4Runner.loadmodel(paths, device)
    else
        placement = map(config.placement) do part
            Mantle.Device(String(part.device)) => Int(part.layers)
        end
        Qwen4Runner.loadmodel(paths, placement...)
    end
    if config.context > model.capacity
        close(model)
        throw(ArgumentError("This checkpoint supports at most $(model.capacity) context tokens"))
    end
    return model
end

function MantleChat.start_session(model::Qwen4Runner.Model, config)
    return Qwen4Runner.Session(model; capacity=Int(config.context),
        prefill_chunk=Int(config.prefill_chunk), lookahead=config.lookahead)
end

MantleChat.end_token(model::Qwen4Runner.Model) = model.tokenizer.eos
MantleChat.decode_text(model::Qwen4Runner.Model, ids) = BR.decode(model.tokenizer, ids)
MantleChat.advance!(s::Qwen4Runner.Session, ids::AbstractVector) = Qwen4Runner.prefill!(s, ids)
MantleChat.advance!(s::Qwen4Runner.Session, id::Integer) = Qwen4Runner.step!(s, id)
MantleChat.reset_session!(s::Qwen4Runner.Session) = Qwen4Runner.reset!(s)

function MantleChat.generate!(emit, s::Qwen4Runner.Session, model, ids, token, count)
    if isnothing(s.stages[1].lookahead)
        return invoke(MantleChat.generate!, Tuple{Any,Any,Any,Any,Any,Any},
                      emit, s, model, ids, token, count)
    end
    return Qwen4Runner.generate_lookahead!(s, Qwen4Runner.PromptDraft(ids), token, count;
                                         stop_at_eos=true, on_tokens=emit)
end

const TOOL_GUIDE = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" *
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
const TOOL_FORMAT = "</tools>\n\nIf you choose to call a function, use exactly this format:\n" *
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n" *
    "{parameter-value}\n</parameter>\n</function>\n</tool_call>"

function ordered_turns(messages)
    turns = collect(messages)
    order = Dict{String,Int}()
    i = 1
    while i <= length(turns)
        turn = turns[i]
        if turn.role == "tool"
            j = i
            while j < length(turns) && turns[j+1].role == "tool"
                j += 1
            end
            results = view(turns, i:j)
            if all(result -> haskey(order, result.tool_call_id), results)
                sort!(results; by=result -> order[result.tool_call_id])
            end
            i = j + 1
        else
            if turn.role == "assistant"
                empty!(order)
                for (j, call) in enumerate(get(turn, :tool_calls, ()))
                    order[String(call.id)] = j
                end
            end
            i += 1
        end
    end
    return turns
end

const REASONING_EFFORTS = ("off", "low", "high", "xhigh")

function reasoning_effort(request)
    effort = String(get(request, :reasoning_effort, "high"))
    effort in REASONING_EFFORTS ||
        throw(ArgumentError("reasoning_effort must be one of $(join(REASONING_EFFORTS, ", "))"))
    return effort
end

# Qwen's recommended sampling for each mode, from Unsloth's Qwen4 guide.
default_sampling(effort) = effort == "off" ?
    Qwen4Runner.Sampling(temperature=0.7f0, top_k=20, top_p=0.8f0, presence_penalty=1.5f0) :
    Qwen4Runner.Sampling(temperature=1f0, top_k=20, top_p=0.95f0)

function MantleChat.configure!(s::Qwen4Runner.Session, request)
    d = default_sampling(reasoning_effort(request))
    options = get(request, :sampling, nothing)
    option(key, default) = isnothing(options) ? default : get(options, key, default)
    sampling = Qwen4Runner.Sampling(temperature=option(:temperature, d.temperature),
        top_k=option(:top_k, d.top_k), top_p=option(:top_p, d.top_p),
        min_p=option(:min_p, d.min_p), presence_penalty=option(:presence_penalty, d.presence_penalty))
    Qwen4Runner.sampling!(s, sampling; seed=option(:seed, nothing))
    return nothing
end

"""Generated text: reasoning until `</think>` unless the prompt closed it, then the answer."""
struct Qwen4Output{T}
    tools::T
    reasoning::Bool
    think_end::Int
end

function MantleChat.decode_output(model::Qwen4Runner.Model, ids, f::Qwen4Output)
    tokenizer = model.tokenizer
    visible(id) = tokenizer.types[id+1] == 1 || id == f.think_end ||
        (!isnothing(f.tools) && (id == f.tools.open_token || id == f.tools.close_token))
    return BR.decode(tokenizer, filter(visible, ids); skipspecial=false)
end

# `</think>` is one control token, so the marker never arrives in parts.
function MantleChat.split_reasoning(f::Qwen4Output, text; final=false)
    f.reasoning || return ("", text)
    marker = findfirst("</think>", text)
    marker === nothing && return (lstrip(text), "")
    return (lstrip(SubString(text, 1, prevind(text, first(marker)))),
            lstrip(SubString(text, nextind(text, last(marker)))))
end

MantleChat.visible_text(f::Qwen4Output, text; final=false) =
    isnothing(f.tools) ? text : MantleChat.visible_text(f.tools, text; final)
MantleChat.output_tool_calls(f::Qwen4Output, text) =
    isnothing(f.tools) ? () : MantleChat.output_tool_calls(f.tools, text)

function qwen4_prompt(model, messages, tools; effort)
    # tokenizer.chat_template in the GGUF. Only framing can introduce control
    # tokens. Message and parameter text cannot. An assistant turn this server
    # generated arrives with its exact tokens in `raw`, so it is rendered as
    # the session saw it and the cached state stays reusable.
    tokenizer = model.tokenizer
    ids = Int[]
    frame(text) = append!(ids, BR.encode(tokenizer, text; ignore_merges=true))
    data(text) = BR._encodeordinary!(ids, tokenizer, text, true)
    frame("<|im_start|>system\nReasoning effort is set to $effort.")
    if !isempty(tools)
        frame(TOOL_GUIDE)
        for tool in tools
            data(JSON3.write(tool))
            frame("\n")
        end
        frame(TOOL_FORMAT)
    end
    frame("<|im_end|>\n")
    for message in ordered_turns(messages)
        role = message.role == "developer" ? "system" : String(message.role)
        frame("<|im_start|>$role\n")
        raw = role == "assistant" ? get(message, :raw, nothing) : nothing
        if !isnothing(raw)
            frame(raw.think_closed ? "<think></think>" : "<think>")
            append!(ids, raw.tokens)
            frame("<|im_end|>\n")
            continue
        end
        content = String(message.content)
        if role == "assistant"
            frame("<think>")
            data(strip(String(something(get(message, :reasoning, nothing), ""))))
            frame("</think>")
            content = strip(content)
        end
        data(content)
        if role == "assistant"
            for call in get(message, :tool_calls, ())
                frame("<tool_call>\n<function=")
                data(call.function.name)
                frame(">\n")
                for (name, value) in pairs(call.function.arguments)
                    occursin(r"[>\r\n]", String(name)) &&
                        throw(ArgumentError("Invalid function parameter name"))
                    frame("<parameter=")
                    data(String(name))
                    frame(">\n")
                    data(value isa AbstractString ? value : JSON3.write(value))
                    frame("\n</parameter>\n")
                end
                frame("</function>\n</tool_call>")
            end
        elseif role == "tool"
            frame("\n")
        end
        frame("<|im_end|>\n")
    end
    frame(effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>")
    return ids
end

MantleChat.prompt_ids(model::Qwen4Runner.Model, messages) =
    qwen4_prompt(model, messages, (); effort="off")

function MantleChat.chat_prompt(model::Qwen4Runner.Model, request)
    tools = get(request, :tools, ())
    effort = reasoning_effort(request)
    ids = qwen4_prompt(model, request.messages, tools; effort)
    format = Qwen4Output(qwen_tool_output(model.tokenizer, tools), effort != "off",
                         model.tokenizer.strtotoken["</think>"])
    return (; ids, format)
end
