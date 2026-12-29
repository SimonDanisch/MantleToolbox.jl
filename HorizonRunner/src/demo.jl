import DNNKernels: RunnerAPI
import QwenTokenizers as BPE

inputs() = (messages=RunnerAPI.Chat(), max_tokens=RunnerAPI.Scalar("Max new tokens", 16:16:1024; default=128),
            effort=RunnerAPI.Choice("Reasoning effort", ["low", "medium", "high"]; default="medium"))
outputs() = RunnerAPI.Text("Reply")

const EFFORT_TAGS = Dict("low" => "ifm|think_faster", "medium" => "ifm|think_fast", "high" => "ifm|think")

struct HorizonChat{M}
    network::M
    tokenizer::BPE.QwenTokenizer
    split::Regex
end

function chat_tokenizer(directory)
    data = JSON3.read(read(joinpath(directory, "tokenizer.json"), String))
    vocab = Dict{String,Int}(String(token) => id for (token, id) in pairs(data.model.vocab))
    ranks = Dict{Tuple{String,String},Int}()
    for (i, merge) in enumerate(data.model.merges)
        parts = merge isa AbstractString ? Base.split(merge, ' '; limit=2) : merge
        ranks[(String(parts[1]), String(parts[2]))] = i
    end
    special = [String(token.content) => Int(token.id) for token in data.added_tokens]
    sort!(special; by = pair -> -ncodeunits(first(pair)))
    for (token, id) in special
        vocab[token] = id
    end
    enc, dec = BPE.bytemap()
    tokenizer = BPE.QwenTokenizer(Dict(id => token for (token, id) in vocab),
                                  vocab, ranks, special, enc, dec)
    pattern = String(data.pre_tokenizer.pretokenizers[1].pattern.Regex)
    split = Regex(replace(pattern, r"\\u([[:xdigit:]]{4})" => s"\\x{\1}"))
    return tokenizer, split
end

function model(; device=RunnerAPI.defaultdevice())
    tokenizer, split = chat_tokenizer(joinpath(assetdir(), "tokenizer"))
    return HorizonChat(horizon32b(; backend=device), tokenizer, split)
end

function chat_prompt(messages, effort)
    io = IOBuffer()
    print(io, "<|ifm|begin_of_text|>")
    for message in messages
        if message.role == "assistant"
            print(io, "<|ifm|im_start|>assistant<ifm|think>\n</ifm|think>",
                  message.content, "<|ifm|im_end|>")
        else
            print(io, "<|ifm|im_start|>", message.role, '\n', message.content, "<|ifm|im_end|>")
        end
    end
    print(io, "<|ifm|im_start|>assistant\n<", EFFORT_TAGS[effort], ">\n")
    return String(take!(io))
end

function (m::HorizonChat)(messages, max_tokens=128, effort="medium"; progress=identity)
    ids = BPE.encode(m.tokenizer, chat_prompt(messages, effort); split=m.split)
    tokens = generate(m.network, ids; maxnew=max_tokens, stop=(1, 250019))
    reply = BPE.decode(m.tokenizer, filter(id -> id ∉ (1, 250019), tokens))
    # Match the reply portion that chat_prompt writes for earlier turns.
    closing = findlast("</" * EFFORT_TAGS[effort] * ">", reply)
    return closing === nothing ? reply : String(lstrip(reply[nextind(reply, last(closing)):end], '\n'))
end

Base.close(m::HorizonChat) = close(m.network.model)
