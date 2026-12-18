"""Byte-level GPT-2 BPE tables stored directly in the Bonsai GGUF, with its BOS and EOS ids."""
struct BonsaiTokenizer
    bpe::QwenTokenizer
    bos::Int
    eos::Int
end

function BonsaiTokenizer(file::GGUFFile)
    md = file.metadata
    String(md["tokenizer.ggml.model"]) == "gpt2" || error("BonsaiRunner supports the GGUF GPT-2 tokenizer")
    tokens = String.(md["tokenizer.ggml.tokens"])
    lookup = Dict(s => i - 1 for (i, s) in enumerate(tokens))
    ranks = Dict{Tuple{String,String},Int}()
    for (i, merge) in enumerate(md["tokenizer.ggml.merges"])
        parts = split(String(merge), ' '; limit=2)
        length(parts) == 2 || error("invalid BPE merge $(repr(merge))")
        ranks[(parts[1], parts[2])] = i - 1
    end
    enc, dec = bytemap()
    types = Int.(md["tokenizer.ggml.token_type"])
    special = sort!([tokens[i] => i-1 for i in eachindex(tokens) if types[i] != 1];
                    by=p -> (-ncodeunits(first(p)), first(p)))
    bpe = QwenTokenizer(Dict(i - 1 => s for (i, s) in enumerate(tokens)), lookup, ranks, special, enc, dec,
                        Set(i - 1 for i in eachindex(tokens) if types[i] != 1), QWEN35_SPLIT)
    BonsaiTokenizer(bpe, Int(get(md, "tokenizer.ggml.bos_token_id", -1)), Int(md["tokenizer.ggml.eos_token_id"]))
end

"""The number of tokens in the vocabulary of `tk`."""
Base.length(tk::BonsaiTokenizer) = length(tk.bpe.tokentostr)

encode(tk::BonsaiTokenizer, text::AbstractString; ignore_merges::Bool=false) = encode(tk.bpe, text; ignore_merges)
decode(tk::BonsaiTokenizer, ids::AbstractVector{<:Integer}; skipspecial::Bool=true) = decode(tk.bpe, ids; skipspecial)

"""A minimal text-only rendering of the checkpoint's Qwen chat template."""
function chatprompt(messages; add_generation_prompt::Bool=true, thinking::Bool=true)
    io = IOBuffer()
    for message in messages
        role = message isa Pair ? first(message) : getproperty(message, :role)
        content = message isa Pair ? last(message) : getproperty(message, :content)
        print(io, "<|im_start|>", role, '\n', content, "<|im_end|>\n")
    end
    if add_generation_prompt
        print(io, "<|im_start|>assistant\n<think>\n")
        thinking || print(io, "\n</think>\n\n")
    end
    String(take!(io))
end
