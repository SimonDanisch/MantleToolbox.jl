"""Text-only Qwen4-35B-A3B inference from split GGUF weights, with Mantle plans."""
module Qwen4Runner

import BonsaiRunner as BR
import DNNKernels as DK
import KernelInterface as KI
import Mantle
import Random
using Pkg.Artifacts: ensure_artifact_installed
include("moe_qwen35.jl")
const MoE = Qwen35MoE
include("qwen4_sparse_attention.jl")
const QSA = Qwen4SparseAttention
include("qwen4_weights.jl")
include("qwen4_mma.jl")
include("qwen4_expert_mma.jl")
include("qwen4_graph.jl")

struct HostWeight{T}
    data::T
    width::Int
    rows::Int
    stride::Int32
end

struct SplitHostWeight{T}
    parts::Vector{T}
    ends::Vector{Int}
    width::Int
end

function host_weight(file, tensor)
    tag, stride, rows = tensor_encoding(tensor)
    tag === Val(:iq4nl) || throw(ArgumentError("Expected IQ4_NL for $(tensor.name)"))
    data = reinterpret(UInt16, mapped_tensor(file, tensor, stride * rows))
    return HostWeight(data, tensor.dims[1], rows, Int32(stride))
end

function host_weight(file::DK.GGUFFile{<:DK.GGUFSplit}, tensor)
    tag, stride, rows = tensor_encoding(tensor)
    tag === Val(:iq4nl) || throw(ArgumentError("Expected IQ4_NL for $(tensor.name)"))
    start = file.data_offset + tensor.offset
    stop = start + UInt64(stride) * UInt64(rows)
    stop <= last(file.path.ends) || error("Truncated tensor $(tensor.name)")
    first_part = findfirst(>(start), file.path.ends)::Int
    last_part = findfirst(>=(stop), file.path.ends)::Int
    first_part == last_part && return HostWeight(
        reinterpret(UInt16, DK.ggufrange(file.path, start, stride * rows)),
        tensor.dims[1], rows, Int32(stride))
    parts = map(first_part:last_part) do i
        base = i == 1 ? UInt64(0) : file.path.ends[i - 1]
        offset = max(start, base)
        bytes = Int(min(stop, file.path.ends[i]) - offset)
        count, remainder = divrem(bytes, stride)
        iszero(remainder) || error("Checkpoint part splits an embedding row in $(tensor.name)")
        data = reinterpret(UInt16, DK.ggufrange(file.path.paths[i], offset - base, bytes))
        HostWeight(data, tensor.dims[1], count, Int32(stride))
    end
    return SplitHostWeight(parts, cumsum(map(p -> p.rows, parts)), tensor.dims[1])
end

function decode_row!(out, weight::SplitHostWeight, row)
    0 <= row < last(weight.ends) || throw(BoundsError(weight, row))
    index = searchsortedfirst(weight.ends, row + 1)
    base = index == 1 ? 0 : weight.ends[index - 1]
    return decode_row!(out, weight.parts[index], row - base)
end

function decode_row!(out, weight::HostWeight, row)
    0 <= row < weight.rows || throw(BoundsError(weight, row))
    length(out) == weight.width || throw(DimensionMismatch("Embedding row width"))
    # The 11 GiB embedding table has 32-bit row IDs and 64-bit byte offsets.
    first_word = Int(row) * (Int(weight.stride) ÷ 2)
    @inbounds for block in 0:(weight.width ÷ 32 - 1)
        base = first_word + 9block
        dst = 32block
        scale = Float32(reinterpret(Float16, weight.data[base + 1]))
        for i in 0:7
            word = weight.data[base + i + 2]
            out[dst + 2i + 1] = scale * IQ4_VALUES[1 + Int(word & 0x000f)]
            out[dst + 2i + 2] = scale * IQ4_VALUES[1 + Int((word >> 8) & 0x000f)]
            out[dst + 2i + 17] = scale * IQ4_VALUES[1 + Int((word >> 4) & 0x000f)]
            out[dst + 2i + 18] = scale * IQ4_VALUES[1 + Int(word >> 12)]
        end
    end
    return out
end

struct TokenHistory
    tokens::NTuple{2,Int}
end

# The device ranks the logits and returns this many candidates per token.
const SAMPLE_CANDIDATES = 40

"""
    Sampling(; temperature=0, top_k=SAMPLE_CANDIDATES, top_p=1, min_p=0, presence_penalty=0)

Token selection from the device's top `SAMPLE_CANDIDATES` logits. The presence
penalty is subtracted from candidates already generated in the current
response. Temperature 0 takes the best penalized candidate. Otherwise the
candidates pass top-k, top-p and min-p in that order after temperature
scaling, as in vLLM.
"""
Base.@kwdef struct Sampling
    temperature::Float32 = 0f0
    top_k::Int = SAMPLE_CANDIDATES
    top_p::Float32 = 1f0
    min_p::Float32 = 0f0
    presence_penalty::Float32 = 0f0
    function Sampling(temperature, top_k, top_p, min_p, presence_penalty)
        temperature >= 0 || throw(ArgumentError("temperature must not be negative"))
        1 <= top_k <= SAMPLE_CANDIDATES ||
            throw(ArgumentError("top_k must be between 1 and $SAMPLE_CANDIDATES"))
        0 < top_p <= 1 || throw(ArgumentError("top_p must be in (0, 1]"))
        0 <= min_p <= 1 || throw(ArgumentError("min_p must be in [0, 1]"))
        return new(temperature, top_k, top_p, min_p, presence_penalty)
    end
end

function sample(rng, p::Sampling, ids::AbstractVector{Int32}, logits::AbstractVector{Float32},
                generated::AbstractSet{Int})
    scores = Float32[logits[i] - (Int(ids[i]) in generated ? p.presence_penalty : 0f0)
                     for i in eachindex(ids)]
    # A stable sort keeps the device's index order among equal scores.
    order = sortperm(scores; rev=true, alg=Base.Sort.DEFAULT_STABLE)
    p.temperature == 0 && return Int(ids[first(order)])
    order = order[1:p.top_k]
    best = scores[first(order)]
    weights = [exp((scores[i] - best) / p.temperature) for i in order]
    weights ./= sum(weights)
    keep = something(findfirst(>=(p.top_p - eps(Float32)), cumsum(weights)), length(weights))
    keep = count(>=(p.min_p * first(weights)), view(weights, 1:keep))
    r = rand(rng) * sum(view(weights, 1:keep))
    for i in 1:keep
        r -= weights[i]
        r <= 0 && return Int(ids[order[i]])
    end
    return Int(ids[order[keep]])
end

struct Engram{T,C}
    lookup::T
    hash::C
    offsets::Vector{UInt64}
    sizes::Vector{UInt64}
    eos::Int
end

function embed_ngrams!(out, engram::Engram, token::Int, history::TokenHistory)
    prev, older = history.tokens
    older = prev == engram.eos ? engram.eos : older
    mixed = (UInt64(token) * engram.hash[1]) ⊻ (UInt64(prev) * engram.hash[2])
    n = length(engram.sizes) ÷ 2
    for heads in (1:n, (n+1):2n)
        for h in heads
            index = Int(engram.offsets[h] + mixed % engram.sizes[h])
            decode_row!(@view(out[((h-1)*engram.lookup.width+1):(h*engram.lookup.width)]), engram.lookup, index)
        end
        mixed ⊻= UInt64(older) * engram.hash[3]
    end
    return out
end

struct Layer{P,A,F,M,N}
    ple::P
    attention::A
    experts::F
    before_attention::M
    before_experts::N
end

struct StageWeights{D,L,G,H,O}
    device::D
    layers::L
    grids::G
    head::H
    output::O
end

struct Model{S,E,P,T}
    stages::S
    embedding::E
    engram::P
    tokenizer::T
    theta::Float32
    capacity::Int
    owned::Vector{Any}
end

function artifact_checkpoint()
    toml = joinpath(@__DIR__, "..", "Artifacts.toml")
    download(shard, part) = joinpath(ensure_artifact_installed(
        "qwen4-35b-a3b-q4kxl-s$shard-p$(lpad(part, 2, '0'))", toml), "weights.gguf.part")
    return (DK.GGUFSplit(ntuple(part -> download(1, part), 13)),
            DK.GGUFSplit(ntuple(part -> download(2, part), 6)))
end

function validated_shards(paths)
    files = map(DK.readgguf, paths)
    isempty(files) && throw(ArgumentError("Expected Qwen4 GGUF paths"))
    metadata = first(files).metadata
    metadata["general.architecture"] == "qwen4exp" || error("Expected qwen4exp")
    for (key, value) in (
            "embedding_length" => WIDTH, "hyper_connection.count" => STREAMS,
            "hyper_connection.low_rank" => MIX_WIDTH, "block_count" => 41, "nextn_predict_layers" => 1,
            "expert_count" => 256, "expert_used_count" => TOPK,
            "expert_feed_forward_length" => EXPERT_WIDTH, "expert_shared_feed_forward_length" => EXPERT_WIDTH,
            "ssm.state_size" => GDN_WIDTH, "ssm.group_count" => GDN_KEY_HEADS,
            "ssm.time_step_rank" => GDN_VALUE_HEADS, "ssm.conv_kernel" => 4,
            "attention.head_count" => QSA.QUERY_HEADS, "attention.head_count_kv" => QSA.KV_HEADS,
            "attention.key_length" => QSA.HEAD_WIDTH, "attention.value_length" => QSA.HEAD_WIDTH,
            "attention.indexer.head_count" => QSA.INDEX_HEADS, "attention.indexer.key_length" => QSA.INDEX_WIDTH,
            "attention.indexer.top_k" => QSA.SELECTED_BLOCKS * QSA.POOL,
            "ple.layers" => [1], "ple.ngram_size" => 3, "ple.conv_kernel" => 4)
        metadata["qwen4exp." * key] == value || error("Unsupported Qwen4 configuration for $key")
    end
    metadata["split.count"] == length(files) || error("Incomplete Qwen4 checkpoint")
    tables = Dict{String,DK.GGUFFile}()
    for file in files, name in keys(file.tensors)
        haskey(tables, name) && error("Duplicate tensor $name")
        tables[name] = file
    end
    return files, metadata, tables
end

"""
    loadmodel(paths, device)
    loadmodel(paths, first_device => number_of_layers, last_device => remaining_layers)

Map the checkpoint's token and n-gram embeddings on the host. Upload the
weights for each contiguous layer range to its Mantle device. Token IDs use
the zero-based GGUF vocabulary.
"""
loadmodel(paths, device::Mantle.Device) = loadmodel(paths, device => 40)
function loadmodel(paths, placement::Pair...)
    files, meta, table = validated_shards(paths)
    !isempty(placement) && sum(last, placement) == 40 && all(p -> last(p) > 0, placement) ||
        throw(ArgumentError("Place all 40 target layers across nonempty device ranges"))
    owned = Any[]
    function upload(device, x)
        b = Mantle.Buffer(device, x)
        push!(owned, b)
        return b
    end
    function tensor(name)
        file = table[name]
        return file, file[name]
    end
    function param(device, name)
        file, t = tensor(name)
        return upload(device, DK.gguffloat(file, t))
    end
    function weight(device, name)
        file, t = tensor(name)
        format, stride, rows = tensor_encoding(t)
        bytes = mapped_tensor(file, t, stride * rows)
        data = upload(device, reinterpret(storage_type(format), bytes))
        return encoded_weight(format, data, t.dims[1], rows, stride)
    end
    function layer(device, i)
        b = "blk.$i."
        w(n) = weight(device, b * n * ".weight")
        p(n) = param(device, b * n)
        mix(kind) = Mixer(p("hc_$(kind)_norm.weight"), w("hc_$(kind)_down_inject"), w("hc_$(kind)_up"))
        experts = (; router=w("ffn_gate_inp"), gate=w("ffn_gate_exps"), up=w("ffn_up_exps"), down=w("ffn_down_exps"),
                    shared_scale=w("ffn_gate_inp_shexp"), shared_gate=w("ffn_gate_shexp"),
                    shared_up=w("ffn_up_shexp"), shared_down=w("ffn_down_shexp"))
        a = if meta["qwen4exp.attention.recurrent_layers"][i+1]
            RecurrentWeights(w("attn_qkv_gate"), w("ssm_beta_alpha"), p("ssm_conv1d.weight"),
                             p("ssm_dt.bias"), p("ssm_a"), w("ssm_out"), p("ssm_norm.weight"))
        else
            SparseWeights(w("attn_q"), w("attn_k"), w("attn_v"), w("attn_output"),
                          p("attn_q_norm.weight"), p("attn_k_norm.weight"),
                          w("indexer.q_proj"), w("indexer.k_proj"), p("indexer.q_norm.weight"),
                          p("indexer.k_norm.weight"))
        end
        ple = i == 1 ? (; key=w("ple_key"), value=w("ple_value"), knorm=p("ple_norm_key.weight"),
                         qnorm=p("ple_norm_query.weight"), convnorm=p("ple_norm_conv.weight"),
                         conv=p("ple_conv1d.weight")) : nothing
        return Layer(ple, a, experts, mix("attn"), mix("ffn"))
    end
    try
        offset = 0
        stages = map(placement) do (device, count)
            Mantle.caps(device).subgroup in (32, 64) ||
                throw(ArgumentError("Qwen4 needs 32- or 64-lane subgroups"))
            grids = (upload(device, IQ3_XXS_GRID), upload(device, IQ3_S_GRID))
            layers = map(offset:offset+count-1) do i
                l = layer(device, i)
                if (i + 1) % 10 == 0 || i + 1 == offset + count
                    @info "Qwen4 layers loaded" through=i+1 device=Mantle.devicename(device)
                end
                l
            end
            offset += count
            head = offset == 40 ? Mixer(param(device, "output_hc_norm.weight"),
                weight(device, "output_hc_down.weight"), weight(device, "output_hc_up.weight")) : nothing
            output = offset == 40 ? weight(device, "output.weight") : nothing
            StageWeights(device, layers, grids, head, output)
        end
        emb = host_weight(tensor("token_embd.weight")...)
        engram = Engram(host_weight(tensor("per_layer_token_embd.weight")...),
            Tuple(UInt64.(meta["qwen4exp.ple.layer_multipliers"])),
            UInt64.(meta["qwen4exp.ple.head_offsets"]), UInt64.(meta["qwen4exp.ple.head_vocab_sizes"]),
            Int(meta["qwen4exp.ple.eos_token_id"]))
        return Model(stages, emb, engram, BR.BonsaiTokenizer(first(files)),
            Float32(meta["qwen4exp.rope.freq_base"]), Int(meta["qwen4exp.context_length"]), owned)
    catch
        foreach(Mantle.free!, reverse(owned))
        rethrow()
    end
end

encoded_weight(::Val{F}, data, k, m, stride) where {F} = EncodedWeight{F,typeof(data)}(data, k, m, stride)
Base.close(model::Model) = (foreach(Mantle.free!, reverse(model.owned)); empty!(model.owned); nothing)

function allocate_state(allocate, ::RecurrentWeights, capacity, format)
    conv = allocate(Float32, 3, CONV_CHANNELS)
    recurrent = allocate(Float32, GDN_WIDTH, GDN_WIDTH, GDN_VALUE_HEADS)
    fill!(conv, 0f0)
    fill!(recurrent, 0f0)
    return (; conv, recurrent)
end
allocate_cache(allocate, ::Val{:q8}, dim, rows) =
    (allocate(UInt32, dim ÷ 4, rows), allocate(Float16, dim ÷ 32, rows))
allocate_cache(allocate, ::Val{:f32}, dim, rows) = (allocate(Float32, dim, rows), nothing)

function allocate_state(allocate, ::SparseWeights, capacity, format)
    rows = capacity * QSA.KV_HEADS
    return (; key=allocate_cache(allocate, format, QSA.HEAD_WIDTH, rows),
            value=allocate_cache(allocate, format, QSA.HEAD_WIDTH, rows),
            index=allocate_cache(allocate, format, QSA.INDEX_WIDTH, max(1, capacity ÷ QSA.POOL)),
            ring=allocate(Float32, QSA.INDEX_WIDTH, QSA.POOL))
end

mutable struct StageReplay{P,I,R,F}
    plan::P
    io::I
    output::R
    initial::Union{Nothing,F}
    function StageReplay(plan::P, io::I, output::R, first::F) where {P,I,R,F}
        return new{P,I,R,F}(plan, io, output, first)
    end
end

const PREFILL_TAIL_CHUNK = 64

struct Stage{D,C,H,T,L,S,R}
    decode::D
    prefill::C
    batch::H
    tail::T
    logits::L
    lookahead::S
    recurrent_state::R
end

mutable struct Session{M,S}
    model::M
    stages::S
    capacity::Int
    position::Int
    failed::Bool
    history::TokenHistory
    token_embedding::Vector{Float32}
    ngram_embedding::Vector{Float32}
    positions::Vector{Int32}
    batch_tokens::Vector{Float32}
    batch_engrams::Vector{Float32}
    batch_positions::Vector{Int32}
    owned::Vector{Any}
    plans::Vector{Any}
    sampling::Sampling
    rng::Random.Xoshiro
    generated::Set{Int}
end

"""
    sampling!(s, sampling; seed=nothing)

Select the following tokens with `sampling` and start a new response, so the
presence penalty only counts tokens generated from here on.
"""
function sampling!(s::Session, sampling::Sampling; seed=nothing)
    s.sampling = sampling
    isnothing(seed) || Random.seed!(s.rng, seed)
    empty!(s.generated)
    return s
end

# The last stage's readback holds SAMPLE_CANDIDATES indices followed by the bits
# of their logits, see `DK.declare_topk!`.
function choose_token(s::Session, candidates::AbstractVector{Int32})
    k = length(candidates) ÷ 2
    token = if s.sampling.temperature == 0 && s.sampling.presence_penalty == 0
        Int(candidates[1])
    else
        sample(s.rng, s.sampling, view(candidates, 1:k),
               reinterpret(Float32, view(candidates, k+1:2k)), s.generated)
    end
    push!(s.generated, token)
    return token
end

function record_stage(w::StageWeights, first, capacity, theta, cache_format, owned, plans;
                      profile, chunk, lookahead)
    function allocate(T, dims...)
        b = Mantle.Buffer(w.device, T, dims)
        push!(owned, b)
        return b
    end
    last = !isnothing(w.head)
    has_ple = any(l -> !isnothing(l.ple), w.layers)
    function allocate_io(columns)
        input = allocate(Float32, first ? WIDTH : RESIDUAL, columns)
        positions = allocate(Int32, columns)
        engram = has_ple ? allocate(Float32, WIDTH, columns) : nothing
        return (; input, positions, engram)
    end
    decode_io = allocate_io(1)
    states = map(l -> allocate_state(allocate, l.attention, capacity, cache_format), w.layers)
    ple_history = has_ple ? allocate(Float32, 9, RESIDUAL) : nothing
    logits = last ? allocate(Float32, w.output.rows) : nothing

    function record(io, output_logits, columns, snapshots=())
        (; input, positions, engram) = io
        g = Mantle.Graph(w.device)
        copy_state!(g, snapshots; name="checkpoint")
        residual = scratch(g, RESIDUAL, columns)
        extent = (RESIDUAL, columns)
        if first
            launch(g, initialize_residual!, (residual, input), extent; group=(128,1))
        else
            launch(g, BR.copy_kernel!, (residual, input, Int32(RESIDUAL*columns)), RESIDUAL*columns)
        end
        for (i, (l, state)) in enumerate(zip(w.layers, states))
            name = "layer.$i"
            mixed = scratch(g, WIDTH, columns)
            branch = scratch(g, WIDTH, columns)
            if !isnothing(l.ple)
                apply_ple!(g, residual, engram, l.ple, ple_history, positions, w.grids; columns)
            end
            inject = mix!(g, mixed, residual, l.before_attention, w.grids; columns, name=name*".attention_input")
            attention!(g, branch, mixed, l.attention, state, positions, w.grids, capacity, theta;
                       columns, name=name*".attention")
            launch(g, inject_streams!, (residual, branch, inject), extent;
                   group=(128,1), name=name*".attention_residual")
            inject = mix!(g, mixed, residual, l.before_experts, w.grids; columns, name=name*".ffn_input")
            feedforward!(g, branch, mixed, l.experts, w.grids; columns, name=name*".ffn")
            launch(g, inject_streams!, (residual, branch, inject), extent;
                   group=(128,1), name=name*".ffn_residual")
        end
        result = if last && output_logits
            head = scratch(g, WIDTH)
            candidates = Mantle.Transient.Buffer(g, Int32, (2SAMPLE_CANDIDATES,))
            mix!(g, head, residual, w.head, w.grids; name="head", inject=false)
            linear!(g, logits, w.output, head, w.grids; name="output_logits")
            DK.declare_topk!(g, candidates, logits, Val(SAMPLE_CANDIDATES); name="candidates")
            candidates
        elseif !last
            Mantle.viewof(residual, (RESIDUAL*columns,))
        else
            nothing
        end
        first_result = isnothing(result) ? nothing : Mantle.Readback(g, result)
        p = Mantle.Plan(g; profile=profile && (output_logits || columns > 1))
        push!(plans, p)
        return StageReplay(Mantle.record!(p), io, result, first_result)
    end

    decode = record(decode_io, true, 1)
    prefill = last ? record(decode_io, false, 1) : decode
    batch = chunk > 1 ? record(allocate_io(chunk), false, chunk) : nothing
    # Reuse the same KV and recurrent state for the remainder of a prompt.
    # This avoids hundreds of one-token submissions after a large batch.
    tail = chunk > PREFILL_TAIL_CHUNK ?
        record(allocate_io(PREFILL_TAIL_CHUNK), false, PREFILL_TAIL_CHUNK) : nothing
    recurrent_state = Any[buffer for state in states for buffer in rollback_state(state)]
    has_ple && push!(recurrent_state, ple_history)
    draft = if lookahead
        snapshots = map(recurrent_state) do state
            allocate(eltype(state), size(state)...), state
        end
        g = Mantle.Graph(w.device)
        copy_state!(g, map(reverse, snapshots); name="restore")
        restore = Mantle.Plan(g)
        push!(plans, restore)
        (; draft=record(decode_io, false, 1, snapshots), restore=Mantle.record!(restore))
    else
        nothing
    end
    return Stage(decode, prefill, batch, tail, logits, draft, recurrent_state)
end

"""
    Session(model; capacity=4096, cache_format=:q8, prefill_chunk=64, profile=false, lookahead=false)

Allocate one sequence's state and record Mantle plans for batched prompt
evaluation and one-token generation. Use `prefill_chunk=1` for the
one-token reference path or `prefill_chunk=256` to batch a long prompt.
With two distinct devices, `lookahead=true` lets
`generate!` overlap the first stage of a draft token with the second stage of
the current token. The full model's greedy prediction verifies the draft.
Close the session when finished.
"""
function Session(model::Model; capacity=4096, cache_format=:q8, profile=false, prefill_chunk=64,
                 lookahead=false)
    1 <= capacity <= model.capacity || throw(ArgumentError("Qwen4 cache capacity must fit the model"))
    cache_format in (:q8, :f32) || throw(ArgumentError("Qwen4 cache format must be :q8 or :f32"))
    1 <= prefill_chunk <= QSA.MAX_PREFILL_CHUNK ||
        throw(ArgumentError("Qwen4 prefill chunk must be in 1:$(QSA.MAX_PREFILL_CHUNK)"))
    if lookahead
        length(model.stages) == 2 && model.stages[1].device !== model.stages[2].device ||
            throw(ArgumentError("Qwen4 lookahead needs two distinct devices"))
    end
    chunk = prefill_chunk < capacity ? prefill_chunk : 1
    owned, plans = Any[], Any[]
    try
        stages = map(enumerate(model.stages) |> Tuple) do (i, stage)
            @info "Recording Qwen4 stage" stage=i capacity device=Mantle.devicename(stage.device)
            record_stage(stage, i == 1, capacity, model.theta, Val(cache_format), owned, plans;
                         profile, chunk, lookahead=lookahead && i == 1)
        end
        return Session(model, stages, capacity, 0, false, TokenHistory((model.engram.eos, model.engram.eos)),
                       zeros(Float32, WIDTH), zeros(Float32, WIDTH), zeros(Int32, 1),
                       zeros(Float32, WIDTH*chunk), zeros(Float32, WIDTH*chunk), zeros(Int32, chunk),
                       owned, plans, Sampling(), Random.Xoshiro(), Set{Int}())
    catch
        foreach(Mantle.free!, reverse(plans))
        foreach(Mantle.free!, reverse(owned))
        rethrow()
    end
end
function Base.close(s::Session)
    foreach(Mantle.free!, reverse(s.plans))
    foreach(Mantle.free!, reverse(s.owned))
    empty!(s.plans)
    empty!(s.owned)
    return nothing
end

"""Clear sequence state while keeping the recorded plans and KV storage."""
function reset!(s::Session)
    require_session(s)
    for (stage, weights) in zip(s.stages, s.model.stages)
        Mantle.waitidle(weights.device)
        for buffer in stage.recurrent_state
            fill!(buffer, zero(eltype(buffer)))
        end
    end
    s.position = 0
    s.history = TokenHistory((s.model.engram.eos, s.model.engram.eos))
    return nothing
end

step!(s::Session, token::Integer; output_logits=true) = run_tokens!(s, (token,); output_logits)

function require_session(s::Session)
    isempty(s.plans) && error("Qwen4 session is closed")
    s.failed && error("Qwen4 session needs to be recreated after a failed execution")
    return nothing
end

function prepare_tokens!(s, embedding, engrams, positions, tokens, position, history)
    for (col, id) in enumerate(tokens)
        token = Int(id)
        indices = ((col-1)*WIDTH+1):(col*WIDTH)
        decode_row!(@view(embedding[indices]), s.model.embedding, token)
        embed_ngrams!(@view(engrams[indices]), s.model.engram, token, history)
        positions[col] = Int32(position + col)
        history = TokenHistory((token, first(history.tokens)))
    end
    return history
end

function submit_stage!(execution::StageReplay, input, positions, engrams)
    io = execution.io
    io.input[:] = input
    io.positions[:] = positions
    isnothing(io.engram) || (io.engram[:] = engrams)
    result = execution.initial
    execution.initial = nothing
    if isnothing(result) && !isnothing(execution.output)
        result = Mantle.Readback(execution.plan.graph, execution.output)
    end
    Mantle.run!(execution.plan)
    return result
end

function prefill_buffers(s, columns)
    columns == length(s.batch_positions) &&
        return s.batch_tokens, s.batch_engrams, s.batch_positions
    return view(s.batch_tokens, 1:WIDTH*columns), view(s.batch_engrams, 1:WIDTH*columns),
           view(s.batch_positions, 1:columns)
end

prefill_replay(s, stage, columns) = columns == length(s.batch_positions) ? stage.batch : stage.tail

function run_tokens!(s::Session, tokens; output_logits)
    require_session(s)
    columns = length(tokens)
    s.position + columns <= s.capacity || throw(ArgumentError("Qwen4 cache is full"))
    batch = columns > 1
    embedding, engrams, positions = batch ? prefill_buffers(s, columns) :
        (s.token_embedding, s.ngram_embedding, s.positions)
    history = prepare_tokens!(s, embedding, engrams, positions, tokens, s.position, s.history)
    x = embedding
    local token_out
    try
        for stage in s.stages
            execution = batch ? prefill_replay(s, stage, columns) :
                (output_logits ? stage.decode : stage.prefill)
            result = submit_stage!(execution, x, positions, engrams)
            if isnothing(result)
                Mantle.waitfor!(execution.plan)
            else
                x = fetch(result)
            end
        end
        token_out = output_logits ? choose_token(s, x) : nothing
    catch
        s.failed = true
        rethrow()
    end
    s.position += columns
    s.history = history
    return token_out
end

function prefill_chunks!(s, stages, prompt, start, stop, chunk)
    while start + chunk - 1 <= stop
        run_tokens!(s, @view(prompt[start:start+chunk-1]); output_logits=false)
        start += chunk
    end
    return start
end

# While the second device processes one chunk, the first device can process
# the next. Keep only one chunk in flight per device because each stage's
# input and output buffers are reused.
function prefill_chunks!(s, stages::Tuple{Stage,Stage}, prompt, start, stop, chunk)
    s.model.stages[1].device === s.model.stages[2].device &&
        return prefill_chunks!(s, nothing, prompt, start, stop, chunk)
    start + chunk - 1 <= stop || return start
    first, second = map(stage -> prefill_replay(s, stage, chunk), stages)
    embedding, engrams, positions = prefill_buffers(s, chunk)
    position, history = s.position, s.history
    second_pending = false
    try
        while start + chunk - 1 <= stop
            tokens = @view prompt[start:start+chunk-1]
            history = prepare_tokens!(s, embedding, engrams, positions, tokens, position, history)
            result = submit_stage!(first, embedding, positions, engrams)
            second_pending && Mantle.waitfor!(second.plan)
            submit_stage!(second, fetch(result), positions, engrams)
            second_pending = true
            start += chunk
            position += chunk
        end
        Mantle.waitfor!(second.plan)
    catch
        s.failed = true
        rethrow()
    end
    s.position, s.history = position, history
    return start
end

"""Append prompt tokens and optionally return the last position's greedy prediction."""
function prefill!(s::Session, prompt::AbstractVector{<:Integer}; output_logits=true)
    require_session(s)
    isempty(prompt) && throw(ArgumentError("A Qwen4 prompt needs at least one token"))
    s.position + length(prompt) <= s.capacity || throw(ArgumentError("Qwen4 cache is full"))
    start = firstindex(prompt)
    stop = lastindex(prompt) - Int(output_logits)
    chunk = length(s.batch_positions)
    chunk > 1 && (start = prefill_chunks!(s, s.stages, prompt, start, stop, chunk))
    if chunk > PREFILL_TAIL_CHUNK
        start = prefill_chunks!(s, s.stages, prompt, start, stop, PREFILL_TAIL_CHUNK)
    end
    for i in start:stop
        step!(s, prompt[i]; output_logits=false)
    end
    return output_logits ? step!(s, last(prompt)) : nothing
end

include("qwen4_lookahead.jl")

"""
Evaluate the zero-based prompt IDs and generate up to `count` tokens greedily.
Feed the last returned token first to continue generation from this session.
"""
function generate!(s::Session, prompt::AbstractVector{<:Integer}, count::Integer; stop_at_eos=true)
    !isempty(prompt) || throw(ArgumentError("A Qwen4 prompt needs at least one token"))
    count >= 0 || throw(ArgumentError("Negative generation length"))
    s.position + length(prompt) + max(0, count - 1) <= s.capacity ||
        throw(ArgumentError("Prompt and requested output exceed the Qwen4 cache"))
    first = prefill!(s, prompt; output_logits=count > 0)
    output = Int[]
    count == 0 && return output
    if !isnothing(s.stages[1].lookahead)
        return generate_lookahead!(s, PromptDraft(prompt), first, count; stop_at_eos).tokens
    end
    token = first
    for i in 1:count
        stop_at_eos && token == s.model.tokenizer.eos && break
        push!(output, token)
        i == count || (token = step!(s, token))
    end
    return output
end

"""Tokenize the prompt with the checkpoint vocabulary and return the generated text."""
function generate!(s::Session, prompt::AbstractString, count::Integer; stop_at_eos=true)
    ids = BR.encode(s.model.tokenizer, prompt; ignore_merges=true)
    return BR.decode(s.model.tokenizer, generate!(s, ids, count; stop_at_eos))
end

end
