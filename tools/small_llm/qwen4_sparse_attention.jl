module Qwen4SparseAttention

import Atomix
import DNNKernels as DK
import KernelInterface as KI
import Mantle

const INDEX_WIDTH = 128
const INDEX_HEADS = 4
const INDEX_SCALE = inv(sqrt(Float32(INDEX_WIDTH)))
const HEAD_WIDTH = 256
const ATTENTION_SCALE = inv(sqrt(Float32(HEAD_WIDTH)))
const QUERY_HEADS = 16
const KV_HEADS = 2
const POOL = 4
const SELECTED_BLOCKS = 512
const TILE = 64
const VALUE_HEADS = 4
const WORKGROUP = 128
const RADIX_TILE = 1024
const ROWS = POOL * SELECTED_BLOCKS + POOL - 1
const INDEX_TILE_ROWS = 32
const INDEX_TILE_TOKENS = 4
const INDEX_TILE_BYTES = sizeof(Float32) * INDEX_WIDTH *
    (INDEX_TILE_ROWS + 1 + INDEX_TILE_TOKENS * INDEX_HEADS)
const MAX_PREFILL_CHUNK = 1536

@inline signed_byte(w, j) = reinterpret(Int32, w << (Int32(24) - Int32(8) * j)) >> 24

include("qwen4_index_mma.jl")

@inline row_sum(value, ::Val{L}, ::Val{L}) where {L} = KI.sub_group_reduce(+, value)
@inline row_sum(value, ::Val{L}, ::Val{SG}) where {L,SG} = shuffle_sum(value, Val(L ÷ 2))
@inline shuffle_sum(value, ::Val{0}) = value
@inline shuffle_sum(value, ::Val{DISTANCE}) where {DISTANCE} =
    shuffle_sum(value + KI.shfl_down(value, DISTANCE), Val(DISTANCE ÷ 2))

# The fixtures and the graph use packed Q8 words and one scale per 32 values,
# matching the Qwen3.6 runner's cache layout.
@inline function q8_value(words, scales, d, row)
    word = @inbounds words[(d - Int32(1)) ÷ Int32(4) + Int32(1), row]
    scale = @inbounds scales[(d - Int32(1)) ÷ Int32(32) + Int32(1), row]
    return scale * Float32(signed_byte(word, (d - Int32(1)) % Int32(4)))
end
@inline q8_value(values, ::Nothing, d, row) = @inbounds values[d, row]

@inline function accumulate_byte(values::NTuple{N,Float32}, queries, x, d,
                                 head_base, token_base, ::Val{H}) where {N,H}
    return ntuple(Val(N)) do i
        head = head_base + Int32((i - 1) % H)
        token = token_base + Int32((i - 1) ÷ H)
        muladd(x, @inbounds(queries[d, head, token]), values[i])
    end
end

@inline function packed_dots(keys, scales, queries, row, head, token,
                            lane, width, dimensions, heads::Val{H}, ::Val{N},
                            reduce = subgroup_sum) where {H,N}
    values = ntuple(_ -> 0f0, Val(H * N))
    for wi in lane:width:(dimensions ÷ Int32(4))
        word = @inbounds keys[wi, row]
        scale = @inbounds scales[(wi - Int32(1)) ÷ Int32(8) + Int32(1), row]
        base = (wi - Int32(1)) * Int32(4) + Int32(1)
        for byte in Int32(0):Int32(3)
            x = scale * Float32(signed_byte(word, byte))
            values = accumulate_byte(values, queries, x, base + byte, head, token, heads)
        end
    end
    return map(reduce, values)
end

@inline subgroup_sum(x) = KI.sub_group_reduce(+, x)

@inline function packed_dots(keys, ::Nothing, queries, row, head, token,
                            lane, width, dimensions, heads::Val{H}, ::Val{N},
                            reduce = subgroup_sum) where {H,N}
    values = ntuple(_ -> 0f0, Val(H * N))
    for d in lane:width:dimensions
        x = @inbounds keys[d, row]
        values = accumulate_byte(values, queries, x, d, head, token, heads)
    end
    return map(reduce, values)
end

function index_scores!(scores, keys, scales, queries, positions, ::Val{N},
                       lanes::Val{W}, subgroup::Val{SG}=lanes) where {N,W,SG}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    group = Int32(KI.get_group_id().x) - Int32(1)
    width = Int32(W)
    lane = local_id % width + Int32(1)
    first_row = (group * Int32(WORKGROUP) + local_id) ÷ width + Int32(1)
    stride = Int32(KI.get_num_groups().x) * Int32(WORKGROUP ÷ W)
    last_token = Int32(KI.get_group_id().y) * Int32(N)
    first_token = last_token - Int32(N) + Int32(1)
    for row in first_row:stride:((@inbounds positions[last_token]) ÷ Int32(POOL))
        # One packed read supplies all four heads for every query.
        values = packed_dots(keys, scales, queries, row, Int32(1), first_token,
                             lane, width, Int32(INDEX_WIDTH), Val(INDEX_HEADS), Val(N),
                             x -> row_sum(x, lanes, subgroup))
        for i in 1:N
            score = 0f0
            for head in 1:INDEX_HEADS
                score += max(0f0, values[(i - 1) * INDEX_HEADS + head])
            end
            token = first_token + Int32(i - 1)
            if lane == 1 && row <= (@inbounds positions[token]) ÷ Int32(POOL)
                @inbounds scores[row, token] = score * INDEX_SCALE
            end
        end
    end
    return nothing
end

# Cache a tile of dequantized keys and four queries in workgroup memory.
# Pad the key stride to avoid shared-memory bank conflicts during staging.
function tiled_index_scores!(scores, keys, scales, queries, positions)
    key_tile = KI.localmemory(Float32, Val((INDEX_TILE_ROWS + 1, INDEX_WIDTH)))
    query_tile = KI.localmemory(Float32, Val((INDEX_WIDTH, INDEX_TILE_TOKENS * INDEX_HEADS)))
    lane = Int32(KI.get_local_id().x - 1)
    first_token = Int32(KI.get_group_id().y - 1) * Int32(INDEX_TILE_TOKENS)
    query_size = Int32(INDEX_WIDTH * INDEX_HEADS)
    for i in lane:Int32(WORKGROUP):Int32(INDEX_TILE_TOKENS) * query_size - Int32(1)
        @inbounds query_tile[i + Int32(1)] = queries[first_token * query_size + i + Int32(1)]
    end
    tile_row = lane % Int32(INDEX_TILE_ROWS) + Int32(1)
    query = lane ÷ Int32(INDEX_TILE_ROWS)
    token = first_token + query + Int32(1)
    head = query * Int32(INDEX_HEADS)
    visible = (@inbounds positions[token]) ÷ Int32(POOL)
    last_row = (@inbounds positions[first_token + Int32(INDEX_TILE_TOKENS)]) ÷ Int32(POOL)
    first_row = Int32(KI.get_group_id().x - 1) * Int32(INDEX_TILE_ROWS)
    stride = Int32(KI.get_num_groups().x) * Int32(INDEX_TILE_ROWS)
    words = Int32(INDEX_WIDTH ÷ 4)
    for offset in first_row:stride:last_row - Int32(1)
        for i in lane:Int32(WORKGROUP):Int32(INDEX_TILE_ROWS) * words - Int32(1)
            row = i ÷ words + Int32(1)
            word = i % words
            address = min(offset + row, last_row)
            packed = @inbounds keys[word + Int32(1), address]
            scale = Float32(@inbounds scales[(word >> 3) + Int32(1), address])
            base = word << 2
            for byte in Int32(0):Int32(3)
                @inbounds key_tile[row, base + byte + Int32(1)] =
                    scale * Float32(signed_byte(packed, byte))
            end
        end
        KI.barrier()
        Base.Cartesian.@nexprs 4 h -> (sum_h = 0f0)
        for k in Int32(1):Int32(INDEX_WIDTH)
            value = @inbounds key_tile[tile_row, k]
            Base.Cartesian.@nexprs 4 h ->
                (sum_h = muladd(value, @inbounds(query_tile[k, head + Int32(h)]), sum_h))
        end
        row = offset + tile_row
        if row <= visible
            score = max(0f0, sum_1) + max(0f0, sum_2) + max(0f0, sum_3) + max(0f0, sum_4)
            @inbounds scores[row, token] = score * INDEX_SCALE
        end
        KI.barrier()
    end
    return nothing
end

# Nonnegative Float32 scores sort by their bit pattern. Prefer earlier blocks
# when scores tie. At most 2^20 blocks fit this representation.
@inline rank_key(score::Float32, block::Int32) =
    (UInt64(reinterpret(UInt32, score)) << 20) | (UInt64(0x000fffff) - UInt64(block - 1))

function reset_selection!(cutoff, rank, count, positions)
    if KI.get_local_id().x == 1
        token = Int32(KI.get_group_id().x)
        @inbounds begin
            cutoff[token] = UInt64(0)
            blocks = positions[token] ÷ Int32(POOL)
            rank[token] = blocks > SELECTED_BLOCKS ? UInt32(SELECTED_BLOCKS) : UInt32(0)
            count[token] = blocks > SELECTED_BLOCKS ? Int32(0) : blocks
        end
    end
    return nothing
end

function dispatch_sizes!(sizes, positions, ::Val{W}) where {W}
    if KI.get_local_id().x == 1
        blocks = (@inbounds positions[1]) ÷ Int32(POOL)
        @inbounds begin
            sizes[1] = blocks * Int32(W)
            sizes[2] = blocks
            sizes[3] = blocks > SELECTED_BLOCKS ? Int32(256) * cld(blocks, Int32(RADIX_TILE)) : Int32(0)
        end
    end
    return nothing
end

# Each workgroup builds one histogram for one contiguous tile of scores.
function histogram!(histograms, scores, positions, cutoff, rank, shift::Int32)
    bins = KI.localmemory(UInt32, Val((256,)))
    lane = Int32(KI.get_local_id().x)
    tile = Int32(KI.get_group_id().x)
    token = Int32(KI.get_group_id().y)
    (@inbounds rank[token]) == 0 && return nothing
    blocks = (@inbounds positions[token]) ÷ Int32(POOL)
    tile > cld(blocks, Int32(RADIX_TILE)) && return nothing
    @inbounds bins[lane] = UInt32(0)
    KI.barrier()
    prefix = (@inbounds cutoff[token]) >> (shift + Int32(8))
    first = (tile - Int32(1)) * Int32(RADIX_TILE) + lane
    for block in first:Int32(256):min(first + Int32(RADIX_TILE - 256), blocks)
        key = rank_key(@inbounds(scores[block, token]), block)
        if key >> (shift + Int32(8)) == prefix
            digit = Int32((key >> shift) & UInt64(0xff)) + Int32(1)
            @inbounds Atomix.@atomic :monotonic bins[digit] += UInt32(1)
        end
    end
    KI.barrier()
    @inbounds histograms[lane, tile, token] = bins[lane]
    return nothing
end

function sum_histograms!(totals, histograms, rank, positions)
    # Split the tile reduction across workgroups, one per band of 16 digits.
    partial = KI.localmemory(UInt32, Val((16, 16)))
    lane = Int32(KI.get_local_id().x) - Int32(1)
    bin = lane % Int32(16) + Int32(1)
    slice = lane ÷ Int32(16) + Int32(1)
    digit = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(16) + bin
    token = Int32(KI.get_group_id().y)
    (@inbounds rank[token]) == 0 && return nothing
    tiles = cld((@inbounds positions[token]) ÷ Int32(POOL), Int32(RADIX_TILE))
    total = UInt32(0)
    for tile in slice:Int32(16):tiles
        total += @inbounds histograms[digit, tile, token]
    end
    @inbounds partial[bin, slice] = total
    KI.barrier()
    if slice == 1
        total = UInt32(0)
        for i in Int32(1):Int32(16)
            total += @inbounds partial[bin, i]
        end
        @inbounds totals[digit, token] = total
    end
    return nothing
end

function select_digit!(cutoff, rank, totals, shift::Int32)
    bands = KI.localmemory(UInt32, Val((16,)))
    band = Int32(KI.get_local_id().x)
    token = Int32(KI.get_group_id().x)
    remaining = @inbounds rank[token]
    remaining == 0 && return nothing
    if band <= 16
        size = UInt32(0)
        for bin in Int32(1):Int32(16)
            digit = (band - Int32(1)) * Int32(16) + bin
            size += @inbounds totals[digit, token]
        end
        @inbounds bands[band] = size
    end
    KI.barrier()
    if band == 1
        for i in Int32(16):-Int32(1):Int32(1)
            band_count = @inbounds bands[i]
            if remaining > band_count
                remaining -= band_count
                continue
            end
            first = (i - Int32(1)) * Int32(16)
            for digit in (first + Int32(16)):-Int32(1):(first + Int32(1))
                digit_count = @inbounds totals[digit, token]
                if remaining <= digit_count
                    @inbounds begin
                        cutoff[token] |= UInt64(digit - Int32(1)) << shift
                        # The prefix already selects exactly the requested number.
                        rank[token] = remaining == digit_count ? UInt32(0) : remaining
                    end
                    return nothing
                end
                remaining -= digit_count
            end
            break
        end
    end
    return nothing
end

function collect_blocks!(selected, count, scores, positions, cutoff)
    first = Int32(KI.get_global_id().x)
    stride = Int32(KI.get_num_groups().x) * Int32(WORKGROUP)
    token = Int32(KI.get_group_id().y)
    blocks = (@inbounds positions[token]) ÷ Int32(POOL)
    if blocks <= SELECTED_BLOCKS
        for block in first:stride:blocks
            @inbounds selected[block, token] = block
        end
        return nothing
    end
    for block in first:stride:blocks
        key = rank_key(@inbounds(scores[block, token]), block)
        if key >= (@inbounds cutoff[token])
            slot = @inbounds Atomix.@atomic :monotonic count[token] += Int32(1)
            @inbounds selected[slot, token] = block
        end
    end
    return nothing
end

# Accumulate values in the same chronological order for all batch widths,
# independently of the order in which the workgroups found the selected blocks.
function sort_selected!(selected, positions)
    token = Int32(KI.get_group_id().x)
    (@inbounds positions[token]) ÷ Int32(POOL) <= SELECTED_BLOCKS && return nothing
    lane = Int32(KI.get_local_id().x) - Int32(1)
    half = Int32(SELECTED_BLOCKS ÷ 2)
    rows = KI.localmemory(Int32, Val((SELECTED_BLOCKS,)))
    @inbounds begin
        rows[lane + Int32(1)] = selected[lane + Int32(1), token]
        rows[lane + half + Int32(1)] = selected[lane + half + Int32(1), token]
    end
    KI.barrier()
    span = Int32(2)
    while span <= SELECTED_BLOCKS
        distance = span >> 1
        while distance > 0
            left = (lane ÷ distance) * (distance << 1) + lane % distance
            right = left + distance
            a = @inbounds rows[left + Int32(1)]
            b = @inbounds rows[right + Int32(1)]
            forward = (left & span) == 0
            @inbounds begin
                rows[left + Int32(1)] = forward ? min(a,b) : max(a,b)
                rows[right + Int32(1)] = forward ? max(a,b) : min(a,b)
            end
            KI.barrier()
            distance >>= 1
        end
        span <<= 1
    end
    @inbounds begin
        selected[lane + Int32(1), token] = rows[lane + Int32(1)]
        selected[lane + half + Int32(1), token] = rows[lane + half + Int32(1)]
    end
    return nothing
end

@inline function cache_position(selected, position, slot, token)
    i = slot - Int32(1)
    blocks = position ÷ Int32(POOL)
    kept = min(blocks, Int32(SELECTED_BLOCKS))
    if i < Int32(POOL) * kept
        block = @inbounds selected[i ÷ Int32(POOL) + Int32(1), token]
        return (block - Int32(1)) * Int32(POOL) + i % Int32(POOL) + Int32(1)
    end
    return (blocks - kept) * Int32(POOL) + slot
end

@inline cache_rows(position) =
    min(position ÷ Int32(POOL), Int32(SELECTED_BLOCKS)) * Int32(POOL) + position % Int32(POOL)

function attention_logits!(logits, kwords, kscales, queries, selected, positions, ::Val{W}) where {W}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    group = Int32(KI.get_group_id().x) - Int32(1)
    heads = QUERY_HEADS ÷ KV_HEADS
    head_token = Int32(KI.get_group_id().y) - Int32(1)
    kvhead = head_token % Int32(KV_HEADS) + Int32(1)
    head = (kvhead - Int32(1)) * Int32(heads) + Int32(1)
    token = head_token ÷ Int32(KV_HEADS) + Int32(1)
    width = Int32(W)
    lane = local_id % width + Int32(1)
    slot = (group * Int32(WORKGROUP) + local_id) ÷ width + Int32(1)
    if slot <= ROWS
        position = @inbounds positions[token]
        row = cache_position(selected, position, slot, token)
        scores = ntuple(_ -> -Inf32, Val(heads))
        if row <= position
            address = (row - Int32(1)) * Int32(KV_HEADS) + kvhead
            scores = packed_dots(kwords, kscales, queries, address, head, token,
                                 lane, width, Int32(HEAD_WIDTH), Val(heads), Val(1))
        end
        if lane == 1
            for h in Int32(1):Int32(heads)
                @inbounds logits[slot, head + h - Int32(1), token] = scores[h] * ATTENTION_SCALE
            end
        end
    end
    return nothing
end

@inline function subgroup_max(value, lane::Int32, width::Int32)
    step = width >> 1
    while step > 0
        partner = ((lane - Int32(1)) ⊻ step) + Int32(1)
        value = max(value, KI.shfl(value, partner))
        step >>= 1
    end
    return value
end

@inline function accumulate_values(values::NTuple{N,Float32}, weights, i, value) where {N}
    return ntuple(Val(N)) do head
        muladd(@inbounds(weights[i, head]), value, values[head])
    end
end

function weighted_values!(partial, maxima, sums, logits, vwords, vscales, selected, positions,
                          ::Val{W}) where {W}
    weights = KI.localmemory(Float32, Val((TILE, VALUE_HEADS)))
    rows = KI.localmemory(Int32, Val((TILE,)))
    d = Int32(KI.get_local_id().x)
    split = Int32(KI.get_group_id().x)
    groups = Int32(QUERY_HEADS ÷ VALUE_HEADS)
    head_token = Int32(KI.get_group_id().y) - Int32(1)
    first_head = head_token % groups * Int32(VALUE_HEADS) + Int32(1)
    token = head_token ÷ groups + Int32(1)
    kvhead = (first_head - Int32(1)) ÷ Int32(QUERY_HEADS ÷ KV_HEADS) + Int32(1)
    width = Int32(W)
    base = (split - Int32(1)) * Int32(TILE)
    position = @inbounds positions[token]
    live = min(Int32(TILE), cache_rows(position) - base)
    head_in_group = (d - Int32(1)) ÷ width + Int32(1)
    lane = (d - Int32(1)) % width + Int32(1)
    if live <= 0
        if head_in_group <= VALUE_HEADS && lane == 1
            head = first_head + head_in_group - Int32(1)
            @inbounds begin
                maxima[split, head, token] = -Inf32
                sums[split, head, token] = 0f0
            end
        end
        return nothing
    end
    if head_in_group <= VALUE_HEADS
        head = first_head + head_in_group - Int32(1)
        first = base + lane
        second = first + width
        lo = lane <= live ? @inbounds(logits[first, head, token]) : -Inf32
        hi = width < TILE && lane + width <= live ? @inbounds(logits[second, head, token]) : -Inf32
        maximum = subgroup_max(max(lo, hi), lane, width)
        wlo = maximum > -Inf32 ? exp(lo - maximum) : 0f0
        whi = maximum > -Inf32 ? exp(hi - maximum) : 0f0
        total = KI.sub_group_reduce(+, wlo + whi)
        @inbounds weights[lane, head_in_group] = wlo
        if width < TILE
            @inbounds weights[lane + width, head_in_group] = whi
        end
        if lane == 1
            @inbounds begin
                maxima[split, head, token] = maximum
                sums[split, head, token] = total
            end
        end
    end
    if d <= live
        row = cache_position(selected, position, base + d, token)
        @inbounds rows[d] = (row - Int32(1)) * Int32(KV_HEADS) + kvhead
    end
    KI.barrier()
    values = ntuple(_ -> 0f0, Val(VALUE_HEADS))
    for i in Int32(1):live
        value = q8_value(vwords, vscales, d, @inbounds(rows[i]))
        values = accumulate_values(values, weights, i, value)
    end
    for head in Int32(1):Int32(VALUE_HEADS)
        @inbounds partial[d, split, first_head + head - Int32(1), token] = values[head]
    end
    return nothing
end

function combine_attention!(out, partial, maxima, sums, splits::Int32)
    d = Int32(KI.get_local_id().x)
    head = Int32(KI.get_group_id().x)
    token = Int32(KI.get_group_id().y)
    maximum = -Inf32
    for split in Int32(1):splits
        maximum = max(maximum, @inbounds maxima[split, head, token])
    end
    total = 0f0
    value = 0f0
    for split in Int32(1):splits
        sum = @inbounds sums[split, head, token]
        iszero(sum) && continue
        weight = exp(@inbounds(maxima[split, head, token]) - maximum)
        total = muladd(weight, sum, total)
        value = muladd(weight, @inbounds(partial[d, split, head, token]), value)
    end
    @inbounds out[d, head, token] = value / total
    return nothing
end

"""
Add the Qwen4 sparse-attention operator to a Mantle graph. Positions are positive,
ascending, and within capacity. The operator reads prepared query tensors
and a contiguous cache whose K/V columns interleave the KV heads for each token.
The index cache contains one prepared key per complete four-token block.
"""
function declare!(g, out, selected, count, scores, positions, index, qindex, k, v, query;
                  capacity::Int, tokens::Int, subgroup::Int)
    subgroup in (32, 64) || throw(ArgumentError("Qwen4 attention requires subgroups of width 32 or 64"))
    blocks = max(1, capacity ÷ POOL)
    capacity > 0 && blocks <= 2^20 || throw(ArgumentError("invalid Qwen4 cache capacity"))
    tokens in 1:MAX_PREFILL_CHUNK || throw(ArgumentError("expected one to $MAX_PREFILL_CHUNK query positions"))
    tiles = cld(blocks, RADIX_TILE)
    splits = cld(ROWS, TILE)
    transient(T, dims...) = Mantle.Transient.Buffer(g, T, dims...)
    cutoff = transient(UInt64, tokens)
    rank = transient(UInt32, tokens)
    logits = transient(Float32, ROWS, QUERY_HEADS, tokens)
    maxima = transient(Float32, splits, QUERY_HEADS, tokens)
    sums = transient(Float32, splits, QUERY_HEADS, tokens)
    partial = transient(Float32, HEAD_WIDTH, splits, QUERY_HEADS, tokens)
    dispatch(kernel, args, size, group, name) =
        Mantle.dispatch!(g, kernel, args, size; group, name)
    rows_per_group = WORKGROUP ÷ subgroup
    # Four neighbouring queries reuse each packed key load. Four lanes per row
    # leave room for more rows in flight than a full subgroup per row.
    packed_batch = index[2] !== nothing && tokens % 4 == 0
    index_lanes = index[2] !== nothing && (tokens == 1 || packed_batch) ? 4 : subgroup
    index_rows_per_group = WORKGROUP ÷ index_lanes
    dispatch(reset_selection!, (cutoff, rank, count, positions), 64tokens, 64, "reset selection")
    # A long-lived decode plan sees both short prefixes and a full cache.
    # Read its active extent from the same buffer as the attention kernels.
    sizes = tokens == 1 && blocks > RADIX_TILE ? transient(Int32, 3) : nothing
    if sizes !== nothing
        dispatch(dispatch_sizes!, (sizes, positions, Val(index_lanes)), 64, 64, "active dispatch sizes")
    end
    active_range(at, static_range) = sizes === nothing ? (static_range, tokens) :
        Mantle.DeviceRange(sizes; at, max=static_range)
    queries_per_group = packed_batch ? 4 : iseven(tokens) ? 2 : (tokens == 3 ? 3 : 1)
    # A batch walks the live rows with a fixed number of workgroups, avoiding
    # a launch over every reserved KV page while evaluating a short prefix.
    index_groups = cld(blocks, index_rows_per_group)
    index_extent = (tokens == 1 ? index_groups : min(index_groups, 128)) * WORKGROUP
    index_range = sizes === nothing ? (index_extent, tokens ÷ queries_per_group) :
        Mantle.DeviceRange(sizes; at=1, max=index_extent)
    caps = Mantle.caps(g.dev)
    if packed_batch && tokens >= 128 && caps.coopmatsubgroup == 32 &&
       caps.sharedbudget >= INDEX_MMA_BYTES && DK.coopmatkernels(caps)
        dispatch(packed_index_mma!, (scores, index..., qindex, positions),
                 index_range, (WORKGROUP, 1), "index scores")
    elseif packed_batch && subgroup == 64 && caps.sharedbudget >= INDEX_TILE_BYTES
        dispatch(tiled_index_scores!, (scores, index..., qindex, positions),
                 index_range, (WORKGROUP, 1), "index scores")
    else
        dispatch(index_scores!, (scores, index..., qindex, positions, Val(queries_per_group),
                                 Val(index_lanes), Val(subgroup)),
                 index_range, (WORKGROUP, 1), "index scores")
    end
    if blocks > SELECTED_BLOCKS
        bins = transient(UInt32, 256, tiles, tokens)
        totals = transient(UInt32, 256, tokens)
        for shift in 48:-8:0
            dispatch(histogram!, (bins, scores, positions, cutoff, rank, Int32(shift)),
                     active_range(3,256tiles), (256, 1), "histogram $shift")
            dispatch(sum_histograms!, (totals, bins, rank, positions),
                     (256 * 16, tokens), (256, 1), "sum bins $shift")
            dispatch(select_digit!, (cutoff, rank, totals, Int32(shift)),
                     64tokens, 64, "select digit $shift")
        end
    end
    collect_groups = cld(blocks, WORKGROUP)
    collect_extent = (tokens == 1 ? collect_groups : min(collect_groups, 32)) * WORKGROUP
    dispatch(collect_blocks!, (selected, count, scores, positions, cutoff),
             active_range(2,collect_extent), (WORKGROUP, 1), "collect blocks")
    if blocks > SELECTED_BLOCKS
        dispatch(sort_selected!, (selected, positions), (SELECTED_BLOCKS ÷ 2) * tokens,
                 SELECTED_BLOCKS ÷ 2, "sort selected blocks")
    end
    dispatch(attention_logits!, (logits, k..., query, selected, positions, Val(subgroup)),
             (cld(ROWS, rows_per_group) * WORKGROUP, KV_HEADS * tokens),
             (WORKGROUP, 1), "indexed QK")
    dispatch(weighted_values!, (partial, maxima, sums, logits, v..., selected, positions, Val(subgroup)),
             (HEAD_WIDTH * splits, (QUERY_HEADS ÷ VALUE_HEADS) * tokens),
             (HEAD_WIDTH, 1), "indexed AV")
    dispatch(combine_attention!, (out, partial, maxima, sums, Int32(splits)),
             (HEAD_WIDTH * QUERY_HEADS, tokens), (HEAD_WIDTH, 1), "combine attention")
    return nothing
end

end
