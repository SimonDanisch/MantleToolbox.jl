"""Qwen's byte-level BPE tokenizer for model prompts."""
module QwenTokenizers

using JSON3

export QwenTokenizer, encode, decode, chatprompt

# `Base.Unicode`, not the `Unicode` stdlib: the same `normalize`, without a
# dependency entry for one call.
const normalize = Base.Unicode.normalize

"""
Byte-level BPE tables for the Qwen tokenizer that ships with a checkpoint, with
the pre-tokenizer `split` that cuts text into words and the special `hidden`
tokens that [`decode`](@ref) leaves out.
"""
struct QwenTokenizer
    tokentostr::Dict{Int,String}
    strtotoken::Dict{String,Int}
    ranks::Dict{Tuple{String,String},Int}
    special::Vector{Pair{String,Int}}
    byteencoder::Vector{Char}
    bytedecoder::Dict{Char,UInt8}
    hidden::Set{Int}
    split::Regex
end
QwenTokenizer(tokentostr, strtotoken, ranks, special, byteencoder, bytedecoder) =
    QwenTokenizer(tokentostr, strtotoken, ranks, special, byteencoder, bytedecoder, Set{Int}(), QWEN_SPLIT)

# GPT-2's printable byte map: the 188 bytes that are already printable keep
# their character, the rest move into the 256..288 range, so a token is always a
# valid string and whitespace is visible in the vocabulary.
function bytemap()
    bs = vcat(collect(UInt8('!'):UInt8('~')), collect(UInt8('¡'):UInt8('¬')),
              collect(UInt8('®'):UInt8('ÿ')))
    cs = Int.(bs)
    n = 0
    for b in 0:255
        if !(UInt8(b) in bs)
            push!(bs, UInt8(b)); push!(cs, 256 + n); n += 1
        end
    end
    enc = Vector{Char}(undef, 256)
    dec = Dict{Char,UInt8}()
    for (b, c) in zip(bs, cs)
        enc[Int(b) + 1] = Char(c)
        dec[Char(c)] = b
    end
    enc, dec
end

# Qwen's pre-tokenizer, copied from `tokenizer.json`'s `pre_tokenizer.Split`
# pattern. PCRE reads it as written; the one Rust spelling Julia does not share
# is `(?i:...)`, which it does.
const QWEN_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

# Qwen3.5's pre-tokenizer. Its combining-mark branch is the one difference from
# Qwen2's otherwise similar expression.
const QWEN35_SPLIT = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

"""
    QwenTokenizer(processordir) -> QwenTokenizer

Load the tokenizer from a `processor/` directory — the layout of the Qwen-Image
2.1 repository, not a GGUF's embedded copy.
"""
function QwenTokenizer(dir::AbstractString)
    vocabpath = joinpath(dir, "vocab.json")
    mergepath = joinpath(dir, "merges.txt")
    addedpath = joinpath(dir, "added_tokens.json")
    for path in (vocabpath, mergepath, addedpath)
        isfile(path) || throw(ArgumentError(
            "No tokenizer table at $path. It is in the `processor/` " *
            "directory of https://huggingface.co/Qwen/Qwen-Image-2.1"))
    end
    vocab = JSON3.read(read(vocabpath, String))
    strtotoken = Dict{String,Int}(String(k) => Int(v) for (k, v) in pairs(vocab))
    ranks = Dict{Tuple{String,String},Int}()
    rank = 0
    for line in eachline(mergepath)
        (isempty(line) || startswith(line, "#")) && continue
        parts = split(line, ' '; limit=2)
        length(parts) == 2 || throw(ArgumentError("invalid BPE merge $(repr(line))"))
        ranks[(String(parts[1]), String(parts[2]))] = rank
        rank += 1
    end
    added = JSON3.read(read(addedpath, String))
    special = Pair{String,Int}[String(k) => Int(v) for (k, v) in pairs(added)]
    for (token, id) in special
        strtotoken[token] = id
    end
    # Longest first: `<|im_start|>` and `<|im_end|>` share a prefix, and a scan
    # that takes the shorter one leaves the rest of the tag as ordinary text.
    sort!(special; by=p -> (-ncodeunits(first(p)), first(p)))
    enc, dec = bytemap()
    QwenTokenizer(Dict(v => k for (k, v) in strtotoken), strtotoken, ranks,
                  special, enc, dec)
end

"""
    QwenTokenizer(json; split = QWEN35_SPLIT) -> QwenTokenizer

The tokenizer of a Hugging Face `tokenizer.json`, read with `JSON3.read`. Its
special added tokens are hidden from [`decode`](@ref).
"""
function QwenTokenizer(data::JSON3.Object; split::Regex=QWEN35_SPLIT)
    data.model.type == "BPE" && data.normalizer.type == "NFC" ||
        throw(ArgumentError("unsupported tokenizer configuration"))
    vocab = Dict(String(s) => Int(i) for (s, i) in pairs(data.model.vocab))
    for added in data.added_tokens
        for flag in (:single_word, :lstrip, :rstrip)
            get(added, flag, false) && throw(ArgumentError("unsupported added-token matching flag"))
        end
        vocab[String(added.content)] = Int(added.id)
    end
    tokentostr = Dict{Int,String}()
    for (s, i) in vocab
        haskey(tokentostr, i) && throw(ArgumentError("duplicate token ID"))
        tokentostr[i] = s
    end
    length(tokentostr) == maximum(keys(tokentostr)) + 1 || throw(ArgumentError("non-contiguous vocabulary"))
    ranks = Dict{Tuple{String,String},Int}()
    for (i, merge) in enumerate(data.model.merges)
        pieces = merge isa AbstractString ? Base.split(String(merge), ' '; limit=2) : String.(merge)
        length(pieces) == 2 || throw(ArgumentError("invalid BPE merge"))
        ranks[(String(pieces[1]), String(pieces[2]))] = i - 1
    end
    enc, dec = bytemap()
    all(c -> haskey(vocab, string(c)), enc) || throw(ArgumentError("missing byte token"))
    special = sort!([String(a.content) => Int(a.id) for a in data.added_tokens];
                    by=p -> (-ncodeunits(first(p)), first(p)))
    hidden = Set{Int}(Int(a.id) for a in data.added_tokens if a.special)
    QwenTokenizer(tokentostr, vocab, ranks, special, enc, dec, hidden, split)
end

function encodeordinary!(out, tk::QwenTokenizer, text::AbstractString, split, ignore_merges)
    for match in eachmatch(split, text)
        mapped = String([tk.byteencoder[Int(b) + 1] for b in codeunits(match.match)])
        if ignore_merges
            id = get(tk.strtotoken, mapped, nothing)
            if id !== nothing
                push!(out, id)
                continue
            end
        end
        syms = [string(c) for c in mapped]
        n = length(syms)
        n == 0 && continue
        # A doubly linked list over the symbols plus a queue of candidate pairs,
        # so a merge costs its two new neighbours rather than a rescan.
        prev = collect(0:n-1)
        next = vcat(collect(2:n), 0)
        queue = Tuple{Int,Int,String,String}[]
        function offer(l, r)
            (l == 0 || r == 0 || isempty(syms[l]) || isempty(syms[r])) && return
            rank = get(tk.ranks, (syms[l], syms[r]), nothing)
            rank === nothing || push!(queue, (rank, l, syms[l], syms[r]))
        end
        for i in 1:n-1
            offer(i, i + 1)
        end
        while !isempty(queue)
            best = 1
            for i in 2:length(queue)
                (queue[i][1], queue[i][2]) < (queue[best][1], queue[best][2]) && (best = i)
            end
            _, l, lt, rt = queue[best]
            deleteat!(queue, best)
            r = next[l]
            # The entry is stale if either side has since been merged away.
            (r == 0 || syms[l] != lt || syms[r] != rt) && continue
            syms[l] = lt * rt; syms[r] = ""
            next[l] = next[r]
            next[r] != 0 && (prev[next[r]] = l)
            offer(prev[l], l); offer(l, next[l])
        end
        i = 1
        while i != 0
            s = syms[i]
            if !isempty(s)
                id = get(tk.strtotoken, s, nothing)
                id === nothing ? throw(ArgumentError(
                    "$(repr(s)) is not in the Qwen tokenizer vocabulary")) :
                    push!(out, id)
            end
            i = next[i]
        end
    end
    out
end

"""
    encode(tokenizer, text; split, ignore_merges = false) -> Vector{Int}

Token ids for `text`, special tags included where they appear literally. With
`ignore_merges`, a word that is a token of its own is that token, without
applying merges.
"""
function encode(tk::QwenTokenizer, text::AbstractString; split::Regex=tk.split, ignore_merges::Bool=false)
    out = Int[]
    isempty(text) && return out
    text = normalize(text, :NFC)
    pos = firstindex(text)
    while pos <= lastindex(text)
        best = nothing
        bestid = 0
        for (special, id) in tk.special
            found = findnext(special, text, pos)
            found === nothing && continue
            if best === nothing || first(found) < first(best) ||
               (first(found) == first(best) && last(found) > last(best))
                best, bestid = found, id
            end
        end
        if best === nothing
            encodeordinary!(out, tk, SubString(text, pos), split, ignore_merges)
            break
        end
        pos < first(best) &&
            encodeordinary!(out, tk, SubString(text, pos, prevind(text, first(best))), split, ignore_merges)
        push!(out, bestid)
        pos = nextind(text, last(best))
    end
    out
end

"""Text for `ids`, with the byte map undone and, with `skipspecial`, the hidden tokens left out."""
function decode(tk::QwenTokenizer, ids::AbstractVector{<:Integer}; skipspecial::Bool=true)
    joined = IOBuffer()
    for id in ids
        skipspecial && Int(id) in tk.hidden && continue
        s = get(tk.tokentostr, Int(id), nothing)
        s === nothing || print(joined, s)
    end
    bytes = UInt8[]
    for c in String(take!(joined))
        b = get(tk.bytedecoder, c, nothing)
        b === nothing ? append!(bytes, codeunits(string(c))) : push!(bytes, b)
    end
    String(bytes)
end

"""
    chatprompt(messages; thinking = false) -> String

The prompt of the pinned Qwen3.5 chat template for plain-text system, user and
assistant `messages` (pairs `role => content`, or named tuples with `role`,
`content` and optionally `reasoning_content`), ending where the assistant's
reply begins. Historical reasoning is removed before the last user query;
assistant messages after it keep an explicit reasoning block. Without
`thinking`, the reply starts after an empty one. Tool-role and multimodal
messages are not supported.
"""
function chatprompt(messages; thinking::Bool=false)
    isempty(messages) && throw(ArgumentError("no messages"))
    parsed = map(messages) do m
        role = string(m isa Pair ? first(m) : m.role)
        role in ("system", "user", "assistant") || throw(ArgumentError("only text chat roles supported"))
        content = m isa Pair ? last(m) : m.content
        content isa AbstractString || throw(ArgumentError("plain text content required"))
        reasoning = m isa Pair || !hasproperty(m, :reasoning_content) ? nothing : m.reasoning_content
        (; role, content=String(strip(content)), reasoning)
    end
    lastquery = findlast(parsed) do m
        m.role == "user" && !(startswith(m.content, "<tool_response>") && endswith(m.content, "</tool_response>"))
    end
    lastquery === nothing && throw(ArgumentError("no user query"))
    io = IOBuffer()
    for (i, m) in enumerate(parsed)
        m.role == "system" && i != 1 && throw(ArgumentError("system message must be first"))
        content = m.content
        print(io, "<|im_start|>", m.role, '\n')
        if m.role == "assistant"
            reasoning = ""
            if m.reasoning isa AbstractString
                reasoning = String(m.reasoning)
            elseif occursin("</think>", content)
                parts = split(content, "</think>"; keepempty=true)
                reasoning = String(lstrip(last(split(rstrip(first(parts), '\n'), "<think>"; keepempty=true)), '\n'))
                content = String(lstrip(last(parts), '\n'))
            end
            i > lastquery && print(io, "<think>\n", strip(reasoning), "\n</think>\n\n")
        end
        print(io, content, "<|im_end|>\n")
    end
    print(io, "<|im_start|>assistant\n<think>\n")
    thinking || print(io, "\n</think>\n\n")
    String(take!(io))
end

end # module
