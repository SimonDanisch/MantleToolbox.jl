function zero_kernel!(a)
    i = KI.get_global_id(Int32).x
    i <= length(a) && (@inbounds a[i] = zero(eltype(a)))
    return nothing
end

"""A new conversation: position 0, and the prompt still to read if it has any tokens."""
function start_kernel!(position, consumed, pending, running, count)
    if KI.get_global_id(Int32).x == 1
        @inbounds begin
            position[1] = Int32(0)
            consumed[1] = Int32(0)
            pending[1] = count[1] > Int32(0) ? Int32(1) : Int32(0)
            running[1] = Int32(0)
        end
    end
    return nothing
end

"""The next `n` prompt tokens into `chunk`, then how many of them are in use: a padded prefill's input."""
function feed_kernel!(chunk, tokens, count, consumed, n::Int32)
    i = KI.get_global_id(Int32).x
    @inbounds if i <= n
        j = consumed[1] + i
        chunk[i] = j <= count[1] ? tokens[j] : Int32(0)
    elseif i == n + Int32(1)
        chunk[i] = min(n, count[1] - consumed[1])
    end
    return nothing
end

function next_chunk_kernel!(consumed, pending, count, n::Int32)
    if KI.get_global_id(Int32).x == 1
        @inbounds begin
            consumed[1] += n
            pending[1] = consumed[1] < count[1] ? Int32(1) : Int32(0)
        end
    end
    return nothing
end

"""Whether decoding goes on: the last token is not a stop token and the context has room."""
function running_kernel!(running, best, position, capacity::Int32, stops::NTuple{2, Int32})
    if KI.get_global_id(Int32).x == 1
        @inbounds begin
            token = best[1]
            running[1] = token != stops[1] && token != stops[2] && position[1] < capacity ? Int32(1) : Int32(0)
        end
    end
    return nothing
end

"""
    graph(network, tokenizer; capacity, chunk, steps, kv_type) -> (; plan, inputs, outputs, buffers)

A greedy conversation with the Qwen3.5 `network` as one recorded plan: the form
`Mantle.export!` writes for a web page. A run with `reset` 1 starts over: it
clears the recurrent state and reads the prompt in padded chunks of `chunk`
tokens. Every run then decodes up to `steps` tokens, until one of the
`tokenizer`'s stop tokens or the end of the context. So a page calls `run` once with the prompt and then again
for every further `steps` tokens, reading the reply as it grows.

  * `tokens`: the prompt, `capacity` `Int32` token ids; `count`: how many are given.
  * `reset`: 1 to start a conversation with the prompt, 0 to continue it.
  * `predictions`: `capacity` `Int32`, the token after each prefix of the
    conversation. After a run, the reply is the tokens from `count` to
    `position`, a stop token last if decoding ended there.
  * `position`: the tokens read and generated so far; `running`: 1 while
    decoding goes on.

Reading the prompt needs the padded prefill, so a WebGPU device.
"""
function graph(network::Qwen.Model, tokenizer::QwenText.Tokenizer; capacity::Int = CONTEXT,
               chunk::Int = 64, steps::Int = 8, kv_type = Float16)
    dev = network.device
    s = Qwen.Session(network; capacity, kv_type)
    stops = Int32.(QwenText.stops(tokenizer))
    tokens, count, reset = Mantle.Buffer(dev, zeros(Int32, capacity)), Mantle.Buffer(dev, Int32[0]), Mantle.Buffer(dev, Int32[0])
    consumed, pending, running = (Mantle.Buffer(dev, Int32[0]) for _ in 1:3)
    input = Mantle.Buffer(dev, zeros(Int32, chunk + 1))
    positions = Mantle.Buffer(dev, zeros(Int32, chunk))
    padded = Mantle.viewof(input, (1,); offset = chunk)
    append!(s.owned, (tokens, count, reset, consumed, pending, running, input, positions))
    g = Mantle.Graph(dev)
    Mantle.repeat!(g, 1, reset) do _
        for state in Iterators.flatten(values(s.recurrent))
            Mantle.dispatch!(g, zero_kernel!, (state,), length(state); name = "reset state")
        end
        Mantle.dispatch!(g, start_kernel!, (s.posref, consumed, pending, running, count), 1; group = 1, name = "start")
        Mantle.repeat!(g, cld(capacity, chunk); while_nonzero = pending) do _
            Mantle.dispatch!(g, feed_kernel!, (input, tokens, count, consumed, Int32(chunk)), chunk + 1; name = "feed")
            Qwen.declare_prefill!(DK.SemanticGraph(g; name = "qwen35_prefill"), s, input, positions, padded, chunk)
            Mantle.dispatch!(g, next_chunk_kernel!, (consumed, pending, count, Int32(chunk)), 1; group = 1, name = "next chunk")
            Mantle.dispatch!(g, running_kernel!, (running, s.best, s.posref, Int32(capacity), stops), 1; group = 1, name = "running")
        end
    end
    Mantle.repeat!(g, steps; while_nonzero = running) do _
        Qwen.declare_decode!(DK.SemanticGraph(g; name = "qwen35_decode"), s)
        Mantle.dispatch!(g, running_kernel!, (running, s.best, s.posref, Int32(capacity), stops), 1; group = 1, name = "running")
    end
    plan = Mantle.Plan(g)
    Mantle.record!(plan)
    return (; plan, inputs = (; tokens, count, reset), outputs = (; predictions = s.predictions, position = s.posref, running),
            buffers = s.owned)
end
