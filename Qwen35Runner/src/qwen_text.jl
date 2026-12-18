module QwenText
using JSON3
using QwenTokenizers: QwenTokenizers, QwenTokenizer, chatprompt

"""The checkpoint's text tokenizer, with its BOS and EOS ids."""
struct Tokenizer
    bpe::QwenTokenizer
    bos::Int
    eos::Int
end

"""Load the checkpoint's `tokenizer.json`. Encoding applies its NFC normalization."""
function Tokenizer(directory::AbstractString)
    bpe = QwenTokenizer(JSON3.read(read(joinpath(directory, "tokenizer.json"), String)))
    Tokenizer(bpe, bpe.strtotoken["<|endoftext|>"], bpe.strtotoken["<|im_end|>"])
end

encode(t::Tokenizer, text::AbstractString) = QwenTokenizers.encode(t.bpe, text)
decode(t::Tokenizer, ids; skipspecial=true) = QwenTokenizers.decode(t.bpe, ids; skipspecial)
"""The tokens that end a reply."""
stops(t::Tokenizer) = (t.bos, t.eos)

"""The prompt of `messages` in the pinned Qwen3.5 chat template, see `QwenTokenizers.chatprompt`."""
render_chat(messages; thinking=false) = chatprompt(messages; thinking)
chat_ids(t::Tokenizer, messages; thinking=false) = encode(t, render_chat(messages; thinking))

end
