module Qwen4SparseAttentionBenchmark

using LinearAlgebra
using Random
using Statistics
import Mantle
include("qwen4_sparse_attention.jl")
const QSA = Qwen4SparseAttention

function packed_cache(rng, width, rows)
    # Represent one 32-value scale as a Float16 value, as GGML does.
    return (rand(rng, UInt32, width ÷ 4, rows),
            Float32.(Float16.(0.003f0 .+ 0.008f0 .* rand(rng, Float32, width ÷ 32, rows))))
end

function dequantize((words, scales), rows)
    bytes = reinterpret(reshape, Int8, vec(words))
    width = 4size(words, 1)
    data = Matrix{Float32}(undef, width, length(rows))
    @inbounds for (col, row) in enumerate(rows), d in 1:width
        data[d, col] = Float32(bytes[(row - 1) * width + d]) * scales[cld(d, 32), row]
    end
    return data
end

function reference(positions, index, qindex, k, v, query)
    qheads = QSA.QUERY_HEADS
    kvheads = QSA.KV_HEADS
    blocks = maximum(positions) ÷ QSA.POOL
    tokens = length(positions)
    pooled = dequantize(index, 1:blocks)
    index_scores = zeros(Float32, blocks, tokens)
    selected = [Int[] for _ in 1:tokens]
    output = similar(query)
    for t in 1:tokens
        visible = positions[t] ÷ QSA.POOL
        products = transpose(view(pooled, :, 1:visible)) * view(qindex, :, :, t)
        scores = vec(sum(max.(products, 0f0); dims=2)) ./ sqrt(Float32(QSA.INDEX_WIDTH))
        index_scores[1:visible, t] .= scores
        kept = min(visible, QSA.SELECTED_BLOCKS)
        order = kept == 0 ? Int[] : partialsortperm(scores, 1:kept; rev=true)
        selected[t] = order
        rows = [(block - 1) * QSA.POOL + member for block in order for member in 1:QSA.POOL]
        append!(rows, (visible * QSA.POOL + 1):positions[t])
        for kvhead in 1:kvheads
            heads = ((kvhead - 1) * (qheads ÷ kvheads) + 1):(kvhead * (qheads ÷ kvheads))
            cache_rows = [(p - 1) * kvheads + kvhead for p in rows]
            keys = dequantize(k, cache_rows)
            values = dequantize(v, cache_rows)
            logits = transpose(keys) * view(query, :, heads, t) ./ sqrt(Float32(QSA.HEAD_WIDTH))
            weights = exp.(logits .- maximum(logits; dims=1))
            output[:, heads, t] .= values * (weights ./ sum(weights; dims=1))
        end
    end
    return (; output, selected, index_scores)
end

"""
Validate and time a recorded Mantle graph with synthetic Qwen4-shaped Q8 caches.
Use `layers=10` to cycle through independent caches for all ten sparse layers.
"""
function run(device; depth=400_000, tokens=1, rounds=30, ties=false, layers=1)
    depth > 0 || throw(ArgumentError("expected a positive context depth"))
    tokens in 1:64 || throw(ArgumentError("expected one to 64 query positions"))
    rounds > 0 || throw(ArgumentError("expected at least one timing round"))
    layers > 0 || throw(ArgumentError("expected at least one sparse layer"))
    positions = Int32.(depth:depth+tokens-1)
    capacity = Int(last(positions))
    blocks = max(1, capacity ÷ QSA.POOL)
    blocks <= 2^20 || throw(ArgumentError("cache exceeds radix key range"))
    rng = MersenneTwister(118)
    resources = Any[]
    function upload(data)
        resource = Mantle.Buffer(device, data)
        push!(resources, resource)
        return resource
    end
    plan = nothing
    timed = nothing
    try
        position_buffer = upload(positions)
        cases = map(1:layers) do _
            index = packed_cache(rng, QSA.INDEX_WIDTH, blocks)
            k = packed_cache(rng, QSA.HEAD_WIDTH, QSA.KV_HEADS * capacity)
            v = packed_cache(rng, QSA.HEAD_WIDTH, QSA.KV_HEADS * capacity)
            qindex = ties ? zeros(Float32, QSA.INDEX_WIDTH, QSA.INDEX_HEADS, tokens) :
                            randn(rng, Float32, QSA.INDEX_WIDTH, QSA.INDEX_HEADS, tokens)
            query = randn(rng, Float32, QSA.HEAD_WIDTH, QSA.QUERY_HEADS, tokens)
            expected = reference(positions, index, qindex, k, v, query)
            out = upload(zeros(Float32, size(query)))
            selected = upload(zeros(Int32, QSA.SELECTED_BLOCKS, tokens))
            counts = upload(zeros(Int32, tokens))
            scores = upload(zeros(Float32, blocks, tokens))
            return (; out, selected, counts, scores, expected, index=map(upload, index),
                    qindex=upload(qindex), k=map(upload, k), v=map(upload, v), query=upload(query))
        end
        function build(profile)
            graph = Mantle.Graph(device)
            subgroup = Mantle.caps(device).subgroup
            for c in cases
                QSA.declare!(graph, c.out, c.selected, c.counts, c.scores, position_buffer,
                             c.index, c.qindex, c.k, c.v, c.query; capacity, tokens, subgroup)
            end
            return Mantle.record!(Mantle.Plan(graph; profile))
        end
        plan = build(false)
        Mantle.run!(plan)
        Mantle.waitfor!(plan)
        score_error = 0f0
        error_max = 0f0
        for (layer, c) in enumerate(cases)
            actual = Array(Mantle.storage(c.out))
            actual_selection = Array(Mantle.storage(c.selected))
            actual_counts = Array(Mantle.storage(c.counts))
            actual_scores = Array(Mantle.storage(c.scores))
            for t in 1:tokens
                expected_blocks = c.expected.selected[t]
                count = actual_counts[t]
                count == length(expected_blocks) ||
                    error("incorrect selected block count at layer $layer query $t: $count")
                sort(actual_selection[1:count, t]) == sort(expected_blocks) ||
                    error("indexer chose different blocks at layer $layer query $t")
                visible = positions[t] ÷ QSA.POOL
                score_error = max(score_error,
                                  maximum(abs, actual_scores[1:visible, t] - c.expected.index_scores[1:visible, t]; init=0f0))
            end
            error_max = max(error_max, maximum(abs, actual - c.expected.output))
        end
        score_error <= 2f-4 || error("indexer maximum error $score_error")
        error_max <= 5f-5 || error("attention maximum error $error_max")
        wall = map(1:rounds) do _
            start = time_ns()
            Mantle.run!(plan)
            Mantle.waitfor!(plan)
            (time_ns() - start) / 1e6
        end
        timed = build(true)
        for _ in 1:rounds+1
            Mantle.run!(timed)
            Mantle.waitfor!(timed)
        end
        stage_medians = [pass.name => pass.gpu_ms for pass in Mantle.timings(timed)
                         if pass.kind === :compute]
        return (; device=Mantle.devicename(device), depth, tokens, layers, ties, error_max, score_error,
                median_wall_ms=median(wall), sum_gpu_stage_medians_ms=sum(last, stage_medians),
                stage_medians)
    finally
        Mantle.waitidle(device)
        isnothing(timed) || Mantle.free!(timed)
        isnothing(plan) || Mantle.free!(plan)
        foreach(Mantle.free!, reverse(resources))
    end
end

end
