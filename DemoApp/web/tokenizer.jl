# The tokenizer of the text demos as a WebAssembly module, built by `build.jl`
# with Whisk: QwenTokenizers' Julia code, trimmed. The page hands it a
# checkpoint's `tokenizer.json` once, then turns a question into the prompt's
# token ids and generated token ids back into text.
using QwenTokenizers: QwenTokenizer, encode, decode, chatprompt
using JSON3

"""What the page's calls share: the tokenizer, and the last result while the page reads it."""
mutable struct Tokenizing
    tokenizer::Union{Nothing, QwenTokenizer}
    ids::Vector{Int32}
    text::Vector{UInt8}
end

const STATE = Tokenizing(nothing, Int32[], UInt8[])

loaded(state::Tokenizing) = something(state.tokenizer)

"""Load the tokenizer from the `n` bytes of a `tokenizer.json` at `json`; returns the vocabulary size."""
Base.@ccallable function tokenizer_load(json::Ptr{UInt8}, n::Int64)::Int64
    STATE.tokenizer = QwenTokenizer(JSON3.read(unsafe_string(json, n)))
    return length(loaded(STATE).tokentostr)
end

"""The chat prompt of one user message, the `n` UTF-8 bytes at `text`; returns the number of ids at `tokenizer_ids()`."""
Base.@ccallable function tokenizer_prompt(text::Ptr{UInt8}, n::Int64)::Int64
    message = (; role = "user", content = unsafe_string(text, n))
    STATE.ids = Int32.(encode(loaded(STATE), chatprompt([message])))
    return length(STATE.ids)
end

Base.@ccallable tokenizer_ids()::Ptr{Int32} = pointer(STATE.ids)

"""The text of the `n` token ids at `ids`, special tokens left out; returns the number of bytes at `tokenizer_text()`."""
Base.@ccallable function tokenizer_decode(ids::Ptr{Int32}, n::Int64)::Int64
    STATE.text = Vector{UInt8}(decode(loaded(STATE), unsafe_wrap(Array, ids, n)))
    return length(STATE.text)
end

Base.@ccallable tokenizer_text()::Ptr{UInt8} = pointer(STATE.text)
