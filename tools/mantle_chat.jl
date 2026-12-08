module MantleChat

using JSON3

# An adapter supplies load_model, start_session, prompt_ids, decode_text,
# end_token, reset_session!, and advance! for its model and session types.
function load_model end
function start_session end
function prompt_ids end
function decode_text end
function end_token end
function reset_session! end
function advance! end

function chat_prompt(model, request)
    if !isempty(get(request, :tools, ())) ||
       any(m -> m.role == "tool" || !isempty(get(m, :tool_calls, ())), request.messages)
        throw(ArgumentError("This model adapter supports text chat only"))
    end
    return (; ids=prompt_ids(model, request.messages), format=nothing)
end

decode_output(model, ids, format) = decode_text(model, ids)
visible_text(format, text; final=false) = text
output_tool_calls(format, text) = ()
"""Split generated text into its reasoning and its answer."""
split_reasoning(format, text; final=false) = ("", text)

"""
Apply the request's `sampling` options and `reasoning_effort` before its prompt
is evaluated. Adapters without a sampler decode greedily.
"""
function configure!(session, request)
    options = get(request, :sampling, nothing)
    isnothing(options) || get(options, :temperature, 0) == 0 ||
        throw(ArgumentError("This model adapter decodes greedily. Set temperature to 0."))
    return nothing
end

mutable struct Conversation{S}
    session::S
    tokens::Vector{Int}
    next_token::Int
    used::Int
end

mutable struct Service{M,C}
    model::M
    config::C
    conversations::Vector{Conversation}
    clock::Int
end

Service(model, config) = Service(model, config, Conversation[], 0)

function choose_conversation!(service, ids; reuse)
    best = nothing
    if reuse
        for entry in service.conversations
            n = length(entry.tokens)
            if 0 < n <= length(ids) && (best === nothing || n > length(best.tokens)) &&
               entry.tokens == view(ids, 1:n)
                best = entry
            end
        end
    end
    if best === nothing
        if length(service.conversations) < service.config.sessions
            best = Conversation(start_session(service.model, service.config), Int[], -1, 0)
            push!(service.conversations, best)
        else
            best = service.conversations[argmin(entry.used for entry in service.conversations)]
            try
                reset_session!(best.session)
            catch
                discard!(service, best)
                rethrow()
            end
            empty!(best.tokens)
        end
    end
    service.clock += 1
    best.used = service.clock
    return best
end

function discard!(service, entry)
    filter!(candidate -> candidate !== entry, service.conversations)
    close(entry.session)
    return nothing
end

function generate!(emit, session, model, ids, token, count)
    out = Int[]
    eos = end_token(model)
    for i in 1:count
        token == eos && break
        push!(out, token)
        emit(out)
        i == count || (token = advance!(session, token))
    end
    return (; tokens=out, next_token=token)
end

function answer!(send, service, request)
    model, config = service.model, service.config
    (; ids, format) = chat_prompt(model, request)
    isempty(ids) && throw(ArgumentError("Prompt has no tokens"))
    available = config.context - length(ids)
    available > 0 ||
        throw(ArgumentError("Prompt leaves no output space in the $(config.context)-token context"))
    maximum = get(request, :max_tokens, nothing)
    maximum = isnothing(maximum) ? config.max_output : Int(maximum)
    1 <= maximum <= config.max_output || throw(ArgumentError("Invalid output length"))
    count = min(maximum, available)
    entry = choose_conversation!(service, ids; reuse=get(request, :cache_prompt, true))
    cached = length(entry.tokens)
    send((; type="start", prompt_tokens=length(ids), cached_tokens=cached))
    try
        configure!(entry.session, request)
        start = time_ns()
        if cached < length(ids)
            entry.next_token = advance!(entry.session, view(ids, cached+1:length(ids)))
        end
        prefill_seconds = (time_ns() - start) / 1e9
        start = time_ns()
        sent = Dict("reasoning" => 0, "token" => 0)
        function send_part(type, text)
            if isvalid(text) && ncodeunits(text) > sent[type]
                send((; type, text=String(SubString(text, sent[type]+1))))
                sent[type] = ncodeunits(text)
            end
        end
        function send_text(text; final=false)
            reasoning, answer = split_reasoning(format, text; final)
            send_part("reasoning", reasoning)
            send_part("token", visible_text(format, answer; final))
            return answer
        end
        result = generate!(entry.session, model, ids, entry.next_token, count) do tokens
            send_text(decode_output(model, tokens, format))
        end
        stopped = result.next_token == end_token(model)
        answer = send_text(decode_output(model, result.tokens, format); final=true)
        calls = output_tool_calls(format, answer)
        # A length-limited reply leaves its last emitted token pending. A
        # reply that reaches EOS has already ingested every emitted token.
        consumed = stopped ? length(result.tokens) : length(result.tokens) - 1
        entry.tokens = vcat(ids, view(result.tokens, 1:consumed))
        entry.next_token = result.next_token
        for call in calls
            send((; type="tool_call", call.name, call.arguments))
        end
        reason = !isempty(calls) ? "tool_calls" : stopped ? "stop" : "length"
        # The generated tokens let the client render this turn exactly as the
        # session holds it, so the next request reuses the cached state.
        send((; type="done", completion_tokens=length(result.tokens), cached_tokens=cached,
               finish_reason=reason, prefill_seconds, tokens=result.tokens,
               decode_seconds=(time_ns() - start) / 1e9))
    catch
        # A failed graph may have partly advanced recurrence. Discard its
        # session so a following request cannot reuse corrupted state.
        discard!(service, entry)
        rethrow()
    end
    return nothing
end

function serve(model, config; input=stdin, output=stdout, prefix="MANTLE_CHAT:")
    service = Service(model, config)
    send(event) = (println(output, prefix, JSON3.write(event)); flush(output))
    try
        # Allocate every slot now, so a missing memory budget fails at startup
        # instead of when a second conversation arrives.
        for _ in 1:config.sessions
            push!(service.conversations, Conversation(start_session(model, config), Int[], -1, 0))
        end
        answer!(_ -> nothing, service,
                (; messages=[(; role="user", content="Say ready.")], max_tokens=1))
        send((; type="ready"))
        for line in eachline(input)
            try
                answer!(send, service, JSON3.read(line))
            catch err
                err isa InterruptException && rethrow()
                showerror(stderr, err, catch_backtrace())
                println(stderr)
                send((; type="error", message=sprint(showerror, err),
                       status=err isa ArgumentError ? 400 : 500))
            end
        end
    finally
        foreach(entry -> close(entry.session), service.conversations)
        close(model)
    end
    return nothing
end

end
