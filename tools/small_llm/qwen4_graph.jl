const WIDTH = 2048
const STREAMS = 4
const RESIDUAL = WIDTH * STREAMS
const MIX_WIDTH = 256
const EPS = 1f-6
const TOPK = 8
const EXPERT_WIDTH = 512
const GDN_WIDTH = 128
const GDN_KEY_HEADS = 16
const GDN_VALUE_HEADS = 32
const GDN_KEYS = GDN_WIDTH * GDN_KEY_HEADS
const GDN_VALUES = GDN_WIDTH * GDN_VALUE_HEADS
const CONV_CHANNELS = 2GDN_KEYS + GDN_VALUES

scratch(g, dims::Int...) = Mantle.Transient.Buffer(g, Float32, dims...)
function launch(g, f, args, n; group=128, name=string(nameof(f)))
    Mantle.dispatch!(g, f, args, n; group, name)
end

@inline sigmoid(x) = inv(1f0 + exp(-x))
@inline silu(x) = x * sigmoid(x)

@inline rms_sum64(values, lane) =
    (@inbounds values[lane] + values[lane + Int32(128)]) +
    (@inbounds values[lane + Int32(64)] + values[lane + Int32(192)])
@inline rms_subgroup_sum(values, lane, ::Val{64}) = rms_sum64(values, lane)
@inline rms_subgroup_sum(values, lane, ::Val{32}) =
    rms_sum64(values, lane) + rms_sum64(values, lane + Int32(32))

function rms_groups!(out, x, weight, width::Int32, subgroup::Val{SG}) where {SG}
    sums = KI.localmemory(Float32, Val((256,)))
    lane = Int32(KI.get_local_id().x)
    offset = (Int32(KI.get_group_id().x) - Int32(1)) * width
    base = (Int32(KI.get_group_id().y) - Int32(1)) * Int32(size(out, 1))
    ss = 0f0
    for d in lane:Int32(256):width
        v = @inbounds x[base + offset + d]
        ss = muladd(v, v, ss)
    end
    @inbounds sums[lane] = ss
    KI.barrier()
    if KI.get_sub_group_id() == 1
        i = Int32(KI.get_sub_group_local_id())
        # Keep the original reduction tree while completing it in one subgroup.
        total = QSA.shuffle_sum(rms_subgroup_sum(sums, i, subgroup), Val(SG ÷ 2))
        i == 1 && (@inbounds sums[1] = inv(sqrt(total / Float32(width) + EPS)))
    end
    KI.barrier()
    gain = @inbounds sums[1]
    for d in lane:Int32(256):width
        i = offset + d
        @inbounds out[base + i] = gain * x[base + i] * weight[i]
    end
    return nothing
end

function mix_down!(out, lo)
    i = Int32(KI.get_global_id().x)
    col = Int32(KI.get_group_id().y)
    @inbounds out[i, col] = silu(lo[i, col] * 0.25f0)
    return nothing
end

function mix_streams!(out, normalized, gates)
    d = Int32(KI.get_global_id().x)
    col = Int32(KI.get_group_id().y)
    total = 0f0
    for h in Int32(0):Int32(STREAMS - 1)
        i = h * Int32(WIDTH) + d
        total = muladd(@inbounds(normalized[i, col]), sigmoid(@inbounds(gates[i, col])), total)
    end
    @inbounds out[d + (col - Int32(1)) * Int32(WIDTH)] = total * 0.25f0
    return nothing
end

@inline activate_mix(value, row) = row < MIX_WIDTH ? silu(value * 0.25f0) : value

function project_mix!(out, normalized, packed, x, grid_xxs, grid_s,
                      stride::Int32, format, ::Val{SG}) where {SG}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    lane = local_id % Int32(SG)
    r = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(128 ÷ SG) + local_id ÷ Int32(SG)
    offsets = ntuple(i -> (Int32(i - 1) * Int32(WIDTH) + r) * stride, Val(STREAMS))
    sums = ntuple(_ -> 0f0, Val(STREAMS))
    for d in (lane << 2):Int32(4SG):Int32(MIX_WIDTH-1)
        previous = sums
        sums = ntuple(Val(STREAMS)) do i
            dot4(format, packed, offsets[i], d, x, Int32(0), grid_xxs, grid_s, previous[i])
        end
    end
    gates = map(value -> KI.sub_group_reduce(+, value), sums)
    if lane == 0
        total = 0f0
        for i in 1:STREAMS
            row = Int32(i - 1) * Int32(WIDTH) + r
            total = muladd(@inbounds(normalized[row + Int32(1)]), sigmoid(gates[i]), total)
        end
        @inbounds out[r + Int32(1)] = total * 0.25f0
    end
    return nothing
end

function inject_streams!(residual, x, inject)
    i = Int32(KI.get_global_id().x) - Int32(1)
    stream = i ÷ Int32(WIDTH) + Int32(1)
    d = i % Int32(WIDTH) + Int32(1)
    col = Int32(KI.get_group_id().y)
    @inbounds residual[i + Int32(1), col] += x[d, col] *
        (2f0 * sigmoid(inject[Int32(MIX_WIDTH) + stream, col] * 0.25f0))
    return nothing
end

struct Mixer{N,D,U}
    norm::N
    down::D
    up::U
end

function mix!(g, out, residual, weights::Mixer, grids; name, inject=true, columns=1)
    norm = scratch(g, RESIDUAL, columns)
    down = scratch(g, MIX_WIDTH + (inject ? STREAMS : 0), columns)
    subgroup = Val(Mantle.caps(g.dev).subgroup)
    launch(g, rms_groups!, (norm, residual, weights.norm, Int32(WIDTH), subgroup), (256STREAMS, columns);
           group=(256,1), name=name*".norm")
    if columns == 1
        linear!(g, down, weights.down, norm, grids; name=name*".down", epilogue=activate_mix)
        up = weights.up
        sg = Mantle.caps(g.dev).subgroup
        activated = Mantle.viewof(down, (MIX_WIDTH,))
        launch(g, project_mix!, (out, norm, up.data, activated, grids..., Int32(up.row_stride),
                                weight_format(up), Val(sg)), WIDTH * sg;
               name=name*".up_mix")
        return down
    end
    activated = scratch(g, MIX_WIDTH, columns)
    gates = scratch(g, RESIDUAL, columns)
    linear!(g, down, weights.down, norm, grids; columns, name=name*".down")
    launch(g, mix_down!, (activated, down), (MIX_WIDTH, columns); group=(128,1), name=name*".silu")
    linear!(g, gates, weights.up, activated, grids; columns, name=name*".up")
    launch(g, mix_streams!, (out, norm, gates), (WIDTH, columns); group=(128,1), name=name*".mix")
    return down
end

function feedforward!(g, out, x, weights, grids; name, columns=1)
    logits = scratch(g, 256, columns)
    selected = Mantle.Transient.Buffer(g, Int32, (TOPK, columns))
    routing = scratch(g, TOPK, columns)
    status = Mantle.Transient.Buffer(g, Int32, (columns,))
    linear!(g, logits, weights.router, x, grids; columns, name=name*".router")
    MoE.declare_router!(g, selected, routing, status, logits; name=name*".select")
    expert_act = scratch(g, EXPERT_WIDTH, TOPK, columns)
    expert_out = scratch(g, WIDTH, TOPK, columns)
    if columns >= 32
        order, offsets = MoE.declare_expert_buckets!(g, selected, status, size(logits, 1); name=name*".group_experts")
        grouped_linear!(g, expert_act, (weights.gate, weights.up), x, grids, order, offsets;
                        name=name*".expert_swiglu")
        grouped_linear!(g, expert_out, (weights.down,), expert_act, grids, order, offsets;
                        name=name*".expert_down", per_expert=true)
    else
        linear_swiglu!(g, expert_act, weights.gate, weights.up, x, grids;
                       columns, name=name*".expert_swiglu", ids=selected)
        linear!(g, expert_out, weights.down, expert_act, grids; name=name*".expert_down",
                columns, ids=selected, per_expert=true)
    end
    sa = scratch(g, EXPERT_WIDTH, columns)
    so = scratch(g, WIDTH, columns)
    sw = scratch(g, 1, columns)
    linear_swiglu!(g, sa, weights.shared_gate, weights.shared_up, x, grids; columns, name=name*".shared_swiglu")
    linear!(g, so, weights.shared_down, sa, grids; columns, name=name*".shared_down")
    linear!(g, sw, weights.shared_scale, x, grids; columns, name=name*".shared_scale")
    MoE.declare_combine!(g, out, expert_out, so, sw, routing, status;
                         name=name*".combine")
    return nothing
end

struct RecurrentWeights{P,A,C,D,O,N}
    qkvz::P
    beta_alpha::A
    conv::C
    dt_bias::D
    decay::D
    output::O
    norm::N
end

struct SparseWeights{Q,K,V,O,N,IQ,IK,IN}
    query::Q
    key::K
    value::V
    output::O
    qnorm::N
    knorm::N
    index_query::IQ
    index_key::IK
    index_qnorm::IN
    index_knorm::IN
end

function attention!(g, out, x, w::RecurrentWeights, state, positions, grids, capacity, theta; name, columns=1)
    columns == 1 || return recurrent_batch!(g, out, x, w, state, grids, columns; name)
    qkvz = scratch(g, CONV_CHANNELS + GDN_VALUES)
    proj = Mantle.viewof(qkvz, (CONV_CHANNELS,))
    z = Mantle.viewof(qkvz, (GDN_VALUES,); offset=CONV_CHANNELS)
    ba = scratch(g, 2GDN_VALUE_HEADS)
    beta = Mantle.viewof(ba, (GDN_VALUE_HEADS,))
    alpha = Mantle.viewof(ba, (GDN_VALUE_HEADS,); offset=GDN_VALUE_HEADS)
    conv = scratch(g, CONV_CHANNELS)
    q = Mantle.viewof(conv, (GDN_KEYS,))
    k = Mantle.viewof(conv, (GDN_KEYS,); offset=GDN_KEYS)
    v = Mantle.viewof(conv, (GDN_VALUES,); offset=2GDN_KEYS)
    delta = scratch(g, GDN_VALUES)
    linear!(g, qkvz, w.qkvz, x, grids; name=name*".qkvz")
    linear!(g, ba, w.beta_alpha, x, grids; name=name*".beta_alpha")
    launch(g, DK.depthwise_conv4_kernel!, (conv, state.conv, proj, w.conv, Int32(CONV_CHANNELS)),
           CONV_CHANNELS; name=name*".conv")
    raw = scratch(g, GDN_VALUES)
    group = 32 * DK.GDN_LANES
    launch(g, DK.gated_delta_net_columns_kernel!,
           (raw, state.recurrent, q, k, v, alpha, beta, w.dt_bias, w.decay, EPS,
            Int32(GDN_KEY_HEADS), Val(DK.GDN_LANES)),
           4 * group * GDN_VALUE_HEADS; group, name=name*".delta")
    launch(g, DK.gated_delta_net_output_kernel!, (delta, raw, z, w.norm, EPS, Val(DK.GDN_LANES), sigmoid),
           GDN_VALUES; group=GDN_WIDTH, name=name*".delta_output")
    linear!(g, out, w.output, delta, grids; name=name*".projection")
    return nothing
end

function split_recurrent_projections!(proj, z, alpha, beta, qkvz, ba)
    i = Int32(KI.get_global_id().x)
    col = Int32(KI.get_group_id().y)
    @inbounds begin
        proj[i, col] = qkvz[i, col]
        i <= GDN_VALUES && (z[i, col] = qkvz[i + Int32(CONV_CHANNELS), col])
        if i <= GDN_VALUE_HEADS
            beta[i, col] = ba[i, col]
            alpha[i, col] = ba[i + Int32(GDN_VALUE_HEADS), col]
        end
    end
    return nothing
end

function recurrent_batch!(g, out, x, w, state, grids, columns; name)
    qkvz = scratch(g, CONV_CHANNELS + GDN_VALUES, columns)
    ba = scratch(g, 2GDN_VALUE_HEADS, columns)
    proj = scratch(g, CONV_CHANNELS, columns)
    z = scratch(g, GDN_VALUES, columns)
    beta = scratch(g, GDN_VALUE_HEADS, columns)
    alpha = scratch(g, GDN_VALUE_HEADS, columns)
    conv = scratch(g, CONV_CHANNELS, columns)
    delta = scratch(g, GDN_VALUES, columns)
    linear!(g, qkvz, w.qkvz, x, grids; columns, name=name*".qkvz")
    linear!(g, ba, w.beta_alpha, x, grids; columns, name=name*".beta_alpha")
    launch(g, split_recurrent_projections!, (proj, z, alpha, beta, qkvz, ba),
           (CONV_CHANNELS, columns); group=(128,1), name=name*".split")
    launch(g, BR.depthwise_conv4_batch_kernel!,
           (conv, state.conv, proj, w.conv, Int32(CONV_CHANNELS), Int32(columns)),
           CONV_CHANNELS; name=name*".conv")
    group = GDN_WIDTH * DK.GDN_LANES
    # Qwen4 repeats the key heads in order, as in the one-token kernel.
    launch(g, DK.gated_delta_net_chunk_kernel!,
           (delta, state.recurrent, conv, alpha, beta, w.dt_bias, w.decay, z, w.norm, EPS,
            Int32(GDN_VALUE_HEADS), Int32(GDN_KEY_HEADS), Int32(columns),
            Val(DK.GDN_LANES), Val(true), Val(128), Val(false), sigmoid),
           group * GDN_VALUE_HEADS; group, name=name*".delta")
    linear!(g, out, w.output, delta, grids; columns, name=name*".projection")
    return nothing
end

function normalize_rope!(out, x, weight, positions, theta::Float32,
                         ::Val{D}, ::Val{GATED}, ::Val{POOLED}) where {D,GATED,POOLED}
    data = KI.localmemory(Float32, Val((D,)))
    squares = KI.localmemory(Float32, Val((D,)))
    d = Int32(KI.get_local_id().x)
    head = Int32(KI.get_group_id().x) - Int32(1)
    col = Int32(KI.get_group_id().y)
    time = @inbounds positions[col]
    POOLED && time % Int32(QSA.POOL) != 0 && return nothing
    xoffset = (col - Int32(1)) * Int32(size(x, 1)) + head * Int32(GATED ? 2D : D)
    value = @inbounds x[xoffset + d]
    @inbounds begin
        data[d] = value
        squares[d] = value * value
    end
    KI.barrier()
    step = Int32(D ÷ 2)
    while step > 0
        d <= step && (@inbounds squares[d] += squares[d + step])
        KI.barrier()
        step >>= 1
    end
    scale = inv(sqrt(@inbounds(squares[1]) / Float32(D) + EPS))
    @inbounds data[d] *= scale * weight[d]
    KI.barrier()
    value = @inbounds data[d]
    if d <= 64
        pos = time - Int32(POOLED ? QSA.POOL : 1)
        pair = (d - Int32(1)) & Int32(31)
        angle = Float32(pos) * exp(-log(theta) * Float32(pair) * 0.03125f0)
        other = @inbounds data[d <= 32 ? d + Int32(32) : d - Int32(32)]
        value = muladd(d <= 32 ? -other : other, sin(angle), value * cos(angle))
    end
    rows = Int32(length(out) ÷ length(positions))
    @inbounds out[(col - Int32(1)) * rows + head * Int32(D) + d] = value
    return nothing
end

function index_pool!(mean, ring, raw, positions)
    d = Int32(KI.get_global_id().x)
    for col in Int32(1):Int32(length(positions))
        position = @inbounds positions[col]
        slot = (position - Int32(1)) % Int32(QSA.POOL) + Int32(1)
        @inbounds ring[d, slot] = raw[d, col]
        if slot == QSA.POOL
            x = 0f0
            for p in Int32(1):Int32(QSA.POOL)
                x += @inbounds ring[d, p]
            end
            @inbounds mean[d, col] = x * 0.25f0
        end
    end
    return nothing
end

@inline q8_tile_max(value, lane, ::Val{0}) = value
@inline q8_tile_max(value, lane, ::Val{DISTANCE}) where {DISTANCE} =
    q8_tile_max(max(value, KI.shfl(value, (lane ⊻ Int32(DISTANCE)) + Int32(1))),
                lane, Val(DISTANCE ÷ 2))

function cache_q8!(words, scales, input, positions, ::Val{HEADS}, ::Val{POOLED}) where {HEADS,POOLED}
    data = KI.localmemory(Float32, Val((32,)))
    lane = Int32(KI.get_local_id().x)
    tile = Int32(KI.get_group_id().x)
    head = Int32(KI.get_group_id().y)
    col = Int32(KI.get_group_id().z)
    position = @inbounds positions[col]
    POOLED && position % Int32(QSA.POOL) != 0 && return nothing
    row = POOLED ? position ÷ Int32(QSA.POOL) : (position - Int32(1)) * Int32(HEADS) + head
    v = @inbounds input[(tile - Int32(1)) * Int32(32) + lane, head, col]
    @inbounds data[lane] = v
    # Each 32-value tile occupies one subgroup.
    wave_lane = Int32(KI.get_sub_group_local_id() - 1)
    d = q8_tile_max(abs(v), wave_lane, Val(16)) / 127f0
    KI.barrier()
    if lane <= 8
        scale = d > 0f0 ? inv(d) : 0f0
        packed = UInt32(0)
        for j in Int32(0):Int32(3)
            x = @inbounds data[(lane - Int32(1)) * Int32(4) + j + Int32(1)]
            q = Base.unsafe_trunc(Int32, round(clamp(x * scale, -127f0, 127f0)))
            packed |= (reinterpret(UInt32, q) & UInt32(255)) << (j * Int32(8))
        end
        @inbounds words[(tile - Int32(1)) * Int32(8) + lane, row] = packed
        lane == 1 && (@inbounds scales[tile, row] = eltype(scales)(d))
    end
    return nothing
end

function cache_dense!(cache, input, positions, ::Val{HEADS}, ::Val{POOLED}) where {HEADS,POOLED}
    d = Int32(KI.get_global_id().x)
    head = Int32(KI.get_group_id().y)
    col = Int32(KI.get_group_id().z)
    position = @inbounds positions[col]
    POOLED && position % Int32(QSA.POOL) != 0 && return nothing
    row = POOLED ? position ÷ Int32(QSA.POOL) : (position - Int32(1)) * Int32(HEADS) + head
    @inbounds cache[d, row] = input[d, head, col]
    return nothing
end

function write_cache!(g, cache, input, positions, width, nheads, pooled; name, columns)
    launch(g, cache_q8!, (cache..., input, positions, Val(nheads), Val(pooled)), (width,nheads,columns);
           group=(32,1,1), name)
end
function write_cache!(g, cache::Tuple{Any,Nothing}, input, positions, width, nheads, pooled; name, columns)
    launch(g, cache_dense!, (first(cache), input, positions, Val(nheads), Val(pooled)), (width,nheads,columns);
           group=(32,1,1), name)
end

function apply_attention_gate!(out, values, qproj)
    i = Int32(KI.get_global_id().x) - Int32(1)
    head = i ÷ Int32(QSA.HEAD_WIDTH)
    col = Int32(KI.get_group_id().y)
    gate = @inbounds qproj[i + (head + Int32(1)) * Int32(QSA.HEAD_WIDTH) + Int32(1), col]
    at = (col - Int32(1)) * Int32(QSA.HEAD_WIDTH * QSA.QUERY_HEADS) + i + Int32(1)
    @inbounds out[at] = values[at] * sigmoid(gate)
    return nothing
end

function attention!(g, out, x, w::SparseWeights, state, positions, grids, capacity, theta; name, columns=1)
    dims, heads, kv = QSA.HEAD_WIDTH, QSA.QUERY_HEADS, QSA.KV_HEADS
    index_dims, index_heads = QSA.INDEX_WIDTH, QSA.INDEX_HEADS
    query = scratch(g, 2dims*heads, columns)
    key = scratch(g, dims*kv, columns)
    value = scratch(g, dims, kv, columns)
    prepared_q = scratch(g, dims, heads, columns)
    prepared_k = scratch(g, dims, kv, columns)
    index_query = scratch(g, index_dims*index_heads, columns)
    iq = scratch(g, index_dims, index_heads, columns)
    index_key = scratch(g, index_dims, columns)
    pooled = scratch(g, index_dims, columns)
    ik = scratch(g, index_dims, 1, columns)
    linear!(g, query, w.query, x, grids; columns, name=name*".q")
    linear!(g, key, w.key, x, grids; columns, name=name*".k")
    linear!(g, value, w.value, x, grids; columns, name=name*".v")
    linear!(g, index_query, w.index_query, x, grids; columns, name=name*".index_query")
    linear!(g, index_key, w.index_key, x, grids; columns, name=name*".index_key")
    for (dst, src, norm, width, nheads, gating) in
            ((prepared_q, query, w.qnorm, dims, heads, true),
             (prepared_k, key, w.knorm, dims, kv, false),
             (iq, index_query, w.index_qnorm, index_dims, index_heads, false))
        launch(g, normalize_rope!, (dst, src, norm, positions, theta, Val(width), Val(gating), Val(false)),
               (width*nheads, columns); group=(width,1), name=name*".normalize_rope")
    end
    launch(g, index_pool!, (pooled, state.ring, index_key, positions), index_dims; name=name*".pool")
    launch(g, normalize_rope!, (ik, pooled, w.index_knorm, positions, theta, Val(index_dims), Val(false), Val(true)),
           (index_dims, columns); group=(index_dims,1), name=name*".pool_rope")
    for (input, cache, width, nheads, pooled) in
            ((prepared_k, state.key, dims, kv, false), (value, state.value, dims, kv, false),
             (ik, state.index, index_dims, 1, true))
        write_cache!(g, cache, input, positions, width, nheads, pooled; columns, name=name*".cache")
    end
    selected = Mantle.Transient.Buffer(g, Int32, (QSA.SELECTED_BLOCKS, columns))
    count = Mantle.Transient.Buffer(g, Int32, (columns,))
    scores = scratch(g, max(1, capacity ÷ QSA.POOL), columns)
    activations = scratch(g, dims, heads, columns)
    gated = scratch(g, dims*heads, columns)
    subgroup = Mantle.caps(g.dev).subgroup
    QSA.declare!(g, activations, selected, count, scores, positions, state.index, iq,
                  state.key, state.value, prepared_q; capacity, tokens=columns, subgroup)
    launch(g, apply_attention_gate!, (gated, activations, query), (dims*heads, columns);
           group=(128,1), name=name*".gate")
    linear!(g, out, w.output, gated, grids; columns, name=name*".projection")
    return nothing
end

function ple_gate!(out, k, q, v)
    sums = KI.localmemory(Float32, Val((256,)))
    lane = Int32(KI.get_local_id().x)
    base = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(WIDTH)
    col = Int32(KI.get_group_id().y)
    acc = 0f0
    for d in lane:Int32(256):Int32(WIDTH)
        acc = muladd(@inbounds(k[base + d, col]), @inbounds(q[base + d, col]), acc)
    end
    @inbounds sums[lane] = acc
    KI.barrier()
    step = Int32(128)
    while step > 0
        lane <= step && (@inbounds sums[lane] += sums[lane + step])
        KI.barrier()
        step >>= 1
    end
    dot = @inbounds sums[1] * 0.022097087f0
    gate = sigmoid(copysign(sqrt(max(abs(dot), EPS)), dot))
    for d in lane:Int32(256):Int32(WIDTH)
        @inbounds out[base + d, col] = v[d, col] * gate
    end
    return nothing
end

function ple_residual!(residual, gated, normalized, history, weight, positions)
    d = Int32(KI.get_global_id().x)
    for col in Int32(1):Int32(length(positions))
        pos = @inbounds positions[col] - Int32(1)
        slot = pos % Int32(9) + Int32(1)
        v = @inbounds normalized[d, col]
        acc = @inbounds v * weight[4, d]
        for j in Int32(1):Int32(3)
            shift = Int32(3) * j
            if pos >= shift
                previous = (pos - shift) % Int32(9) + Int32(1)
                acc = muladd(@inbounds(history[previous, d]), @inbounds(weight[Int32(4) - j, d]), acc)
            end
        end
        @inbounds begin
            history[slot, d] = v
            residual[d, col] += gated[d, col] + silu(acc)
        end
    end
    return nothing
end

function apply_ple!(g, residual, embeddings, weights, history, positions, grids; columns=1)
    subgroup = Val(Mantle.caps(g.dev).subgroup)
    key = scratch(g, RESIDUAL, columns)
    value = scratch(g, WIDTH, columns)
    kn = scratch(g, RESIDUAL, columns)
    qn = scratch(g, RESIDUAL, columns)
    gated = scratch(g, RESIDUAL, columns)
    norm = scratch(g, RESIDUAL, columns)
    linear!(g, key, weights.key, embeddings, grids; columns, name="ple.key")
    linear!(g, value, weights.value, embeddings, grids; columns, name="ple.value")
    for (out, x, gamma) in ((kn, key, weights.knorm), (qn, residual, weights.qnorm))
        launch(g, rms_groups!, (out, x, gamma, Int32(WIDTH), subgroup), (256STREAMS, columns);
               group=(256,1), name="ple.norm")
    end
    launch(g, ple_gate!, (gated, kn, qn, value), (256STREAMS, columns); group=(256,1))
    launch(g, rms_groups!, (norm, gated, weights.convnorm, Int32(WIDTH), subgroup), (256STREAMS, columns);
           group=(256,1), name="ple.convnorm")
    launch(g, ple_residual!, (residual, gated, norm, history, weights.conv, positions), RESIDUAL)
    return nothing
end

function initialize_residual!(residual, embedding)
    i = Int32(KI.get_global_id().x) - Int32(1)
    col = Int32(KI.get_group_id().y)
    @inbounds residual[i + Int32(1), col] = embedding[i % Int32(WIDTH) + Int32(1), col]
    return nothing
end
