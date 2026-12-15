include("qwen4_codebooks.jl")

const IQ4_VALUES = (-127f0, -104f0, -83f0, -65f0, -49f0, -35f0, -22f0, -10f0,
                    1f0, 13f0, 25f0, 38f0, 53f0, 69f0, 89f0, 113f0)
const FORMATS = Dict(0 => (:f32, 1, 4), 1 => (:f16, 1, 2), 8 => (:q8, 32, 34),
                     12 => (:q4k, 256, 144), 13 => (:q5k, 256, 176), 14 => (:q6k, 256, 210),
                     18 => (:iq3xxs, 256, 98), 20 => (:iq4nl, 32, 18),
                     21 => (:iq3s, 256, 110), 23 => (:iq4xs, 256, 136),
                     30 => (:bf16, 1, 2))

struct EncodedWeight{F,B}
    data::B
    width::Int
    rows::Int
    row_stride::Int
end

function tensor_encoding(t)
    haskey(FORMATS, t.typeid) || throw(ArgumentError("Unsupported GGML type $(t.typeid) in $(t.name)"))
    tag, count, bytes = FORMATS[t.typeid]
    width = t.dims[1]
    width % count == 0 || throw(DimensionMismatch("GGML block size for $(t.name)"))
    return Val(tag), (width ÷ count) * bytes, prod(t.dims[2:end])
end

mapped_tensor(file, tensor, n::Int) = DK.ggufrange(file.path, file.data_offset + tensor.offset, n)

storage_type(::Val{:f32}) = Float32
storage_type(::Val) = UInt16
weight_format(::EncodedWeight{F}) where {F} = Val(F)

@inline function byte(data, i::Int32)
    word = @inbounds data[(i >> 1) + Int32(1)]
    return UInt32((word >> ((i & Int32(1)) << 3)) & UInt16(0xff))
end

@inline half(data, i::Int32) = Float32(reinterpret(Float16, @inbounds(data[(i >> 1) + Int32(1)])))
@inline function pack4(data, i::Int32)
    x = UInt32(@inbounds data[(i >> 1) + Int32(1)])
    y = UInt32(@inbounds data[(i >> 1) + Int32(2)])
    return x | (y << 16)
end

@inline component(::Val{:f32}, data, row, d, _, __) = @inbounds data[(row >> 2) + d + Int32(1)]
@inline component(::Val{:f16}, data, row, d, _, __) = half(data, row + Int32(2) * d)
@inline component(::Val{:bf16}, data, row, d, _, __) =
    reinterpret(Float32, UInt32(@inbounds(data[(row >> 1) + d + Int32(1)])) << 16)

@inline function component(::Val{:q8}, data, row, d, _, __)
    base = row + (d >> 5) * Int32(34)
    q = byte(data, base + Int32(2) + (d & Int32(31)))
    return half(data, base) * Float32(reinterpret(Int8, UInt8(q)))
end

@inline function kquant_scale_offset(data, base, group)
    if group < 4
        byte(data, base + group + Int32(4)) & UInt32(63),
        byte(data, base + group + Int32(8)) & UInt32(63)
    else
        mixed = byte(data, base + group + Int32(8))
        ((byte(data, base + group) >> 6) << 4) | (mixed & UInt32(15)),
        ((byte(data, base + group + Int32(4)) >> 6) << 4) | (mixed >> 4)
    end
end

@inline function component(::Val{:q4k}, data, row, d, _, __)
    base = row + (d >> 8) * Int32(144)
    group = (d & Int32(255)) >> 5
    scale, offset = kquant_scale_offset(data, base, group)
    code = byte(data, base + Int32(16) + ((group >> 1) << 5) + (d & Int32(31)))
    value = (code >> ((group & Int32(1)) << 2)) & UInt32(15)
    return half(data, base) * Float32(scale * value) - half(data, base + Int32(2)) * Float32(offset)
end

@inline function component(::Val{:q5k}, data, row, d, _, __)
    base = row + (d >> 8) * Int32(176)
    group = (d & Int32(255)) >> 5
    lane = d & Int32(31)
    scale, offset = kquant_scale_offset(data, base, group)
    code = byte(data, base + Int32(48) + ((group >> 1) << 5) + lane)
    low = (code >> ((group & Int32(1)) << 2)) & UInt32(15)
    high = (byte(data, base + Int32(16) + lane) >> group) & UInt32(1)
    value = low | (high << 4)
    return half(data, base) * Float32(scale * value) - half(data, base + Int32(2)) * Float32(offset)
end

@inline function component(::Val{:q6k}, data, row, d, _, __)
    base = row + (d >> 8) * Int32(210)
    h = (d >> 7) & Int32(1)
    group = (d >> 5) & Int32(3)
    j = d & Int32(31)
    lo = byte(data, base + (h << 6) + ((group & Int32(1)) << 5) + j)
    hi = byte(data, base + Int32(128) + (h << 5) + j)
    q = ((lo >> ((group >> 1) << 2)) & UInt32(15)) | (((hi >> (group << 1)) & UInt32(3)) << 4)
    scale = byte(data, base + Int32(192) + ((d & Int32(255)) >> 4))
    return half(data, base + Int32(208)) *
           Float32(Int32(q) - Int32(32)) * Float32(reinterpret(Int8, UInt8(scale)))
end

@inline function component(::Val{:iq3xxs}, data, row, d, grid, _)
    base = row + (d >> 8) * Int32(98)
    j = d & Int32(255)
    aux = pack4(data, base + Int32(66) + ((j >> 5) << 2))
    sign7 = (aux >> (((j >> 3) & Int32(3)) * Int32(7))) & UInt32(127)
    signs = sign7 | (UInt32(count_ones(sign7) & 1) << 7)
    code = byte(data, base + Int32(2) + (j >> 2))
    word = @inbounds grid[Int32(code) + Int32(1)]
    value = Float32((word >> ((j & Int32(3)) << 3)) & UInt32(255))
    scale = (0.25f0 + Float32(aux >> 28) * 0.5f0) * half(data, base)
    return ifelse(((signs >> (j & Int32(7))) & UInt32(1)) != 0, -scale, scale) * value
end

@inline function component(::Val{:iq3s}, data, row, d, _, grid)
    base = row + (d >> 8) * Int32(110)
    j = d & Int32(255)
    group = j >> 5
    hi = byte(data, base + Int32(66) + group)
    code = byte(data, base + Int32(2) + (j >> 2)) |
           (((hi >> ((j >> 2) & Int32(7))) & UInt32(1)) << 8)
    word = @inbounds grid[Int32(code) + Int32(1)]
    value = Float32((word >> ((j & Int32(3)) << 3)) & UInt32(255))
    signs = byte(data, base + Int32(74) + (j >> 3))
    scales = byte(data, base + Int32(106) + (group >> 1))
    scale = (1f0 + 2f0 * Float32((scales >> ((group & Int32(1)) << 2)) & UInt32(15))) * half(data, base)
    return ifelse(((signs >> (j & Int32(7))) & UInt32(1)) != 0, -scale, scale) * value
end

@inline function iq4_value(data, offset, d)
    code = byte(data, offset + (d & Int32(15)))
    ix = Int32((code >> (((d >> 4) & Int32(1)) << 2)) & UInt32(15)) + Int32(1)
    return @inbounds IQ4_VALUES[ix]
end

@inline function component(::Val{:iq4nl}, data, row, d, _, __)
    base = row + (d >> 5) * Int32(18)
    return half(data, base) * iq4_value(data, base + Int32(2), d)
end

@inline function component(::Val{:iq4xs}, data, row, d, _, __)
    base = row + (d >> 8) * Int32(136)
    group = (d >> 5) & Int32(7)
    high = @inbounds data[(base >> 1) + Int32(2)]
    low = byte(data, base + Int32(4) + (group >> 1))
    scale = ((UInt32(high) >> (group << 1)) & UInt32(3)) << 4 |
            ((low >> ((group & Int32(1)) << 2)) & UInt32(15))
    return half(data, base) * Float32(Int32(scale) - Int32(32)) *
           iq4_value(data, base + Int32(8) + (group << 4), d)
end

@inline function row_index(::Val{false}, r, h, m, _)
    return r
end
@inline function row_index(::Val{true}, r, h, m, ids)
    expert = @inbounds ids[h]
    return expert < 0 ? Int32(-1) : expert * m + r
end

@inline dot4(format, data, offset, d, x, xoffset, xxs, s, acc) =
    quad_dot(packed_quad(format, data, offset, d, xxs, s), x, xoffset + d, acc)

@inline function packed_codes(::Val{:q8}, data, offset, d)
    base = offset + (d >> 5) * Int32(34)
    word = pack4(data, base + Int32(2) + (d & Int32(31)))
    codes = ntuple(j -> Float32(reinterpret(Int8, (word >> ((j - 1) << 3)) % UInt8)), Val(4))
    return codes, half(data, base)
end

@inline function q8_quad(data, offset, d)
    codes, scale = packed_codes(Val(:q8), data, offset, d)
    return map(code -> scale * code, codes)
end

@inline function quad_dot(weights, x, offset, acc)
    for j in Int32(1):Int32(4)
        acc = muladd(weights[j], @inbounds(x[offset + j]), acc)
    end
    return acc
end

@inline packed_quad(::Val{:q8}, data, offset, d, _, __) = q8_quad(data, offset, d)
@inline packed_quad(format, data, offset, d, xxs, s) =
    ntuple(j -> component(format, data, offset, d + Int32(j-1), xxs, s), Val(4))

@inline function packed_codes(::Val{:q6k}, data, offset, d)
    base = offset + (d >> 8) * Int32(210)
    h = (d >> 7) & Int32(1)
    group = (d >> 5) & Int32(3)
    j = d & Int32(31)
    lo = pack4(data, base + (h << 6) + ((group & Int32(1)) << 5) + j)
    hi = pack4(data, base + Int32(128) + (h << 5) + j)
    encoded_scale = byte(data, base + Int32(192) + ((d & Int32(255)) >> 4))
    scale = half(data, base + Int32(208)) * Float32(reinterpret(Int8, encoded_scale % UInt8))
    lows = (lo >> ((group >> 1) << 2)) & UInt32(0x0f0f0f0f)
    highs = (hi >> (group << 1)) & UInt32(0x03030303)
    codes = lows | (highs << 4)
    values = ntuple(Val(4)) do i
        Float32(Int32((codes >> ((i-1) << 3)) & UInt32(63)) - Int32(32))
    end
    return values, scale
end

@inline function packed_quad(format::Val{:q6k}, data, offset, d, _, __)
    codes, scale = packed_codes(format, data, offset, d)
    return map(code -> code * scale, codes)
end

@inline function packed_quad(::Val{:iq4xs}, data, offset, d, _, __)
    base = offset + (d >> 8) * Int32(136)
    group = (d >> 5) & Int32(7)
    high = @inbounds data[(base >> 1) + Int32(2)]
    low = byte(data, base + Int32(4) + (group >> 1))
    code = ((UInt32(high) >> (group << 1)) & UInt32(3)) << 4 |
           ((low >> ((group & Int32(1)) << 2)) & UInt32(15))
    scale = half(data, base) * Float32(Int32(code) - Int32(32))
    word = pack4(data, base + Int32(8) + (group << 4) + (d & Int32(15)))
    high_nibble = (d >> 2) & Int32(4)
    return ntuple(Val(4)) do j
        q = Int32((word >> (((j-1) << 3) + high_nibble)) & UInt32(15)) + Int32(1)
        scale * (@inbounds IQ4_VALUES[q])
    end
end

@inline function signed_grid_quad(word, signs, scale)
    return ntuple(Val(4)) do i
        j = i-1
        value = Float32((word >> (j << 3)) & UInt32(255))
        ifelse(((signs >> j) & UInt32(1)) != 0, -scale, scale) * value
    end
end

@inline function iq3_word(::Val{:iq3xxs}, data, offset, d, grid, _)
    base = offset + (d >> 8) * Int32(98)
    j = d & Int32(255)
    aux = pack4(data, base + Int32(66) + ((j >> 5) << 2))
    sign7 = (aux >> (((j >> 3) & Int32(3)) * Int32(7))) & UInt32(127)
    signs = sign7 | (UInt32(count_ones(sign7) & 1) << 7)
    code = byte(data, base + Int32(2) + (j >> 2))
    scale = (0.25f0 + Float32(aux >> 28) * 0.5f0) * half(data, base)
    word = @inbounds grid[Int32(code) + Int32(1)]
    return word, signs >> (j & Int32(4)), scale
end

@inline function iq3_word(::Val{:iq3s}, data, offset, d, _, grid)
    base = offset + (d >> 8) * Int32(110)
    j = d & Int32(255)
    group = j >> 5
    hi = byte(data, base + Int32(66) + group)
    code = byte(data, base + Int32(2) + (j >> 2)) |
           (((hi >> ((j >> 2) & Int32(7))) & UInt32(1)) << 8)
    signs = byte(data, base + Int32(74) + (j >> 3))
    scales = byte(data, base + Int32(106) + (group >> 1))
    scale = (1f0 + 2f0 * Float32((scales >> ((group & Int32(1)) << 2)) & UInt32(15))) * half(data, base)
    word = @inbounds grid[Int32(code) + Int32(1)]
    return word, signs >> (j & Int32(4)), scale
end

@inline function packed_quad(format::Union{Val{:iq3xxs}, Val{:iq3s}}, data, offset, d, xxs, s)
    return signed_grid_quad(iq3_word(format, data, offset, d, xxs, s)...)
end

@inline projection_identity(value, row) = value

# Unroll the packed loads while keeping the per-lane accumulation order.
@inline function projection_sum(packed, x, offset, xoffset, lane, k, grids, format, ::Val{SG}) where {SG}
    step = Int32(4SG)
    d = lane << 2
    acc = 0f0
    while d + step < k
        acc = dot4(format, packed, offset, d, x, xoffset, grids..., acc)
        acc = dot4(format, packed, offset, d + step, x, xoffset, grids..., acc)
        d += step << 1
    end
    if d < k
        acc = dot4(format, packed, offset, d, x, xoffset, grids..., acc)
    end
    return acc
end

function matrix_vector!(out, packed, x, ids, grid_xxs, grid_s,
                        k::Int32, m::Int32, stride::Int32, slots::Int32, format, routed::Val{R},
                        ::Val{PER_EXPERT}, ::Val{SG},
                        epilogue::F=projection_identity) where {R,PER_EXPERT,SG,F}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    lane = local_id % Int32(SG)
    r = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(128 ÷ SG) + local_id ÷ Int32(SG)
    h = Int32(KI.get_group_id().y)
    if r < m
        index = row_index(routed, r, h, m, ids)
        acc = 0f0
        if index >= 0
            offset = index * stride
            column = PER_EXPERT ? h - Int32(1) : (h - Int32(1)) ÷ slots
            xoffset = column * k
            acc = projection_sum(packed, x, offset, xoffset, lane, k, (grid_xxs, grid_s), format, Val(SG))
        end
        acc = KI.sub_group_reduce(+, acc)
        lane == 0 && (@inbounds out[(h - Int32(1)) * m + r + Int32(1)] = epilogue(acc, r))
    end
    return nothing
end

function q8_projection_tile!(out, packed, x, k::Int32, m::Int32, stride::Int32,
                             ::Val{SG}, ::Val{COLUMNS}) where {SG,COLUMNS}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    lane = local_id % Int32(SG)
    row = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(128 ÷ SG) + local_id ÷ Int32(SG)
    first = (Int32(KI.get_group_id().y) - Int32(1)) * Int32(COLUMNS)
    if row < m
        offset = row * stride
        sums = ntuple(_ -> 0f0, Val(COLUMNS))
        for d in (lane << 2):Int32(4SG):k-Int32(1)
            weights = q8_quad(packed, offset, d)
            previous = sums
            sums = ntuple(Val(COLUMNS)) do i
                quad_dot(weights, x, (first + Int32(i - 1)) * k + d, previous[i])
            end
        end
        sums = map(a -> KI.sub_group_reduce(+, a), sums)
        if lane == 0
            for i in Int32(1):Int32(COLUMNS)
                @inbounds out[(first + i - Int32(1)) * m + row + Int32(1)] = sums[i]
            end
        end
    end
    return nothing
end

# Stage packed weight blocks once per output tile. Each thread accumulates
# four output rows and two prompt columns in Float32.
function packed_prompt_gemm!(out, packed, x, grid_xxs, grid_s,
                             k::Int32, m::Int32, stride::Int32, format)
    weights = KI.localmemory(Float32, Val((64,16)))
    input = KI.localmemory(Float32, Val((32,16)))
    lane = Int32(KI.get_local_id().x) - Int32(1)
    row_base = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(64)
    col_base = (Int32(KI.get_group_id().y) - Int32(1)) * Int32(32)
    row = lane >> 2
    part = (lane & Int32(3)) << 2
    out_row = (lane & Int32(15)) << 2
    out_col = (lane >> 4) << 1
    weight_row = min(m - Int32(1), row_base + row) * stride
    Base.Cartesian.@nexprs 4 r -> Base.Cartesian.@nexprs 2 c -> (acc_r_c = 0f0)
    for base in Int32(0):Int32(16):k-Int32(1)
        quant = packed_quad(format, packed, weight_row, base + part, grid_xxs, grid_s)
        Base.Cartesian.@nexprs 4 i -> begin
            @inbounds weights[row + Int32(1), part + Int32(i)] = quant[i]
            if lane < Int32(128)
                @inbounds input[row + Int32(1), part + Int32(i)] =
                    x[(col_base + row) * k + base + part + Int32(i)]
            end
        end
        KI.barrier()
        for at in Int32(1):Int32(16)
            Base.Cartesian.@nexprs 4 r -> (w_r = @inbounds weights[out_row + Int32(r), at])
            Base.Cartesian.@nexprs 2 c -> (x_c = @inbounds input[out_col + Int32(c), at])
            Base.Cartesian.@nexprs 4 r -> Base.Cartesian.@nexprs 2 c ->
                (acc_r_c = muladd(w_r, x_c, acc_r_c))
        end
        KI.barrier()
    end
    Base.Cartesian.@nexprs 4 r -> Base.Cartesian.@nexprs 2 c -> begin
        i = row_base + out_row + Int32(r)
        j = col_base + out_col + Int32(c) - Int32(1)
        i <= m && (@inbounds out[j * m + i] = acc_r_c)
    end
    return nothing
end

function linear!(g, out, weight::EncodedWeight, x, grids;
                 name, ids=nothing, per_expert=false, columns=1, epilogue=projection_identity)
    sg = Mantle.caps(g.dev).subgroup
    slots = isnothing(ids) ? 1 : size(ids, 1)
    m = isnothing(ids) ? weight.rows : size(out, 1)
    length(out) == m * slots * columns || throw(DimensionMismatch("Projection output for $name"))
    length(x) == weight.width * columns * (per_expert ? slots : 1) ||
        throw(DimensionMismatch("Projection input for $name"))
    format = weight_format(weight)
    if epilogue === projection_identity && isnothing(ids) && columns >= 128 && columns % 32 == 0 &&
            m >= 256 && weight.width % 32 == 0 && prompt_mma_available(g.dev)
        return staged_prompt_mma!(g, out, weight, x, grids, m, columns; name)
    end
    # Narrow products expose too few output tiles, especially with a long K.
    if epilogue === projection_identity && isnothing(ids) && m >= 1024 && columns % 32 == 0 && weight.width % 16 == 0
        return Mantle.dispatch!(g, packed_prompt_gemm!,
            (out, weight.data, x, grids..., Int32(weight.width), Int32(m), Int32(weight.row_stride), format),
            (256 * cld(m,64), columns ÷ 32); group=(256,1), name)
    end
    if epilogue === projection_identity && isnothing(ids) && columns >= 8 && columns % 4 == 0 && format === Val(:q8)
        extent = (128 * cld(m, 128 ÷ sg), columns ÷ 4)
        return Mantle.dispatch!(g, q8_projection_tile!,
            (out, weight.data, x, Int32(weight.width), Int32(m), Int32(weight.row_stride), Val(sg), Val(4)),
            extent; group=(128,1), name)
    end
    extent = (128 * cld(m, 128 ÷ sg), slots * columns)
    Mantle.dispatch!(g, matrix_vector!,
        (out, weight.data, x, ids, grids..., Int32(weight.width), Int32(m),
         Int32(weight.row_stride), Int32(slots), format, Val(!isnothing(ids)), Val(per_expert), Val(sg), epilogue),
        extent; group=(128, 1), name)
end

function matrix_vector_swiglu!(out, gate, up, x, ids, grid_xxs, grid_s,
                               k::Int32, m::Int32, gate_stride::Int32, up_stride::Int32, slots::Int32,
                               gate_format, up_format, routed, ::Val{SG}) where {SG}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    lane = local_id % Int32(SG)
    r = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(128 ÷ SG) + local_id ÷ Int32(SG)
    slot = Int32(KI.get_group_id().y)
    if r < m
        index = row_index(routed, r, slot, m, ids)
        a = 0f0
        b = 0f0
        if index >= 0
            gate_row = index * gate_stride
            up_row = index * up_stride
            xoffset = ((slot - Int32(1)) ÷ slots) * k
            for d in (lane << 2):Int32(4SG):k-Int32(1)
                a = dot4(gate_format, gate, gate_row, d, x, xoffset, grid_xxs, grid_s, a)
                b = dot4(up_format, up, up_row, d, x, xoffset, grid_xxs, grid_s, b)
            end
        end
        a = KI.sub_group_reduce(+, a)
        b = KI.sub_group_reduce(+, b)
        lane == 0 && (@inbounds out[(slot - Int32(1)) * m + r + Int32(1)] = silu(a) * b)
    end
    return nothing
end

function linear_swiglu!(g, out, gate::EncodedWeight, up::EncodedWeight, x, grids;
                        name, ids=nothing, columns=1)
    gate.width == up.width && gate.width * columns == length(x) && gate.rows == up.rows ||
        throw(DimensionMismatch("SwiGLU projections for $name"))
    sg = Mantle.caps(g.dev).subgroup
    m = isnothing(ids) ? gate.rows : size(out, 1)
    slots = isnothing(ids) ? 1 : size(ids, 1)
    length(out) == m * slots * columns || throw(DimensionMismatch("SwiGLU output for $name"))
    if isnothing(ids) && columns >= 128 && columns % 32 == 0 &&
            m >= 256 && gate.width % 32 == 0 && prompt_mma_available(g.dev)
        a = Mantle.Transient.Buffer(g, Float32, (m, columns))
        b = Mantle.Transient.Buffer(g, Float32, (m, columns))
        linear!(g, a, gate, x, grids; columns, name=name*".gate")
        linear!(g, b, up, x, grids; columns, name=name*".up")
        return Mantle.dispatch!(g, prompt_swiglu!, (out, a, b), 128cld(length(out),128);
                                group=128, name)
    end
    extent = (128 * cld(m, 128 ÷ sg), slots * columns)
    Mantle.dispatch!(g, matrix_vector_swiglu!,
        (out, gate.data, up.data, x, ids, grids..., Int32(gate.width), Int32(m),
         Int32(gate.row_stride), Int32(up.row_stride), Int32(slots), weight_format(gate), weight_format(up),
         Val(!isnothing(ids)), Val(sg)), extent; group=(128, 1), name)
end

@inline function grouped_rows!(out, packed::NTuple{P,Any}, x, order, grids,
                               k::Int32, m::Int32, strides, formats, topk::Int32,
                               row::Int32, weight_row::Int32, lane::Int32, start::Int32,
                               ::Val{PER_EXPERT}, ::Val{SG}, ::Val{C}) where {P,PER_EXPERT,SG,C}
    slots = ntuple(i -> @inbounds(order[start + Int32(i)]), Val(C))
    offsets = map(slot -> (PER_EXPERT ? slot : slot ÷ topk) * k, slots)
    sum_a = sum_b = ntuple(_ -> 0f0, Val(C))
    for d in (lane << 2):Int32(4SG):k-Int32(1)
        a = packed_quad(formats[1], packed[1], weight_row * strides[1], d, grids...)
        prev_a = sum_a
        sum_a = ntuple(i -> quad_dot(a, x, offsets[i] + d, prev_a[i]), Val(C))
        if P == 2
            b = packed_quad(formats[2], packed[2], weight_row * strides[2], d, grids...)
            prev_b = sum_b
            sum_b = ntuple(i -> quad_dot(b, x, offsets[i] + d, prev_b[i]), Val(C))
        end
    end
    total = map(a -> KI.sub_group_reduce(+, a), sum_a)
    if P == 2
        total = map((a, b) -> silu(a) * KI.sub_group_reduce(+, b), total, sum_b)
    end
    if lane == 0
        for i in 1:C
            @inbounds out[slots[i] * m + row + Int32(1)] = total[i]
        end
    end
    return nothing
end

function grouped_projection!(out, packed, x, order, offsets, grid_xxs, grid_s,
                             k::Int32, m::Int32, strides, formats, topk::Int32,
                             per_expert::Val{PER_EXPERT}, subgroup::Val{SG},
                             tile::Val{C}) where {PER_EXPERT,SG,C}
    local_id = Int32(KI.get_local_id().x) - Int32(1)
    lane = local_id % Int32(SG)
    row = (Int32(KI.get_group_id().x) - Int32(1)) * Int32(128 ÷ SG) + local_id ÷ Int32(SG)
    expert = Int32(KI.get_group_id().y) - Int32(1)
    start = @inbounds offsets[expert + Int32(1)]
    stop = @inbounds offsets[expert + Int32(2)]
    (row >= m || stop == start) && return nothing
    args = (out, packed, x, order, (grid_xxs, grid_s), k, m, strides, formats, topk,
            row, expert * m + row, lane)
    while stop - start >= Int32(C)
        grouped_rows!(args..., start, per_expert, subgroup, tile)
        start += Int32(C)
    end
    if C > 4 && stop - start >= Int32(4)
        grouped_rows!(args..., start, per_expert, subgroup, Val(4))
        start += Int32(4)
    end
    remaining = stop - start
    if remaining == Int32(3)
        grouped_rows!(args..., start, per_expert, subgroup, Val(3))
    elseif remaining == Int32(2)
        grouped_rows!(args..., start, per_expert, subgroup, Val(2))
    elseif remaining == Int32(1)
        grouped_rows!(args..., start, per_expert, subgroup, Val(1))
    end
    return nothing
end

function grouped_linear!(g, out, weights, x, grids, order, offsets; name, per_expert=false)
    caps = Mantle.caps(g.dev)
    sg = caps.subgroup
    m, topk, columns = size(out)
    n_experts = length(offsets) - 1
    k = first(weights).width
    all(w -> w.rows == m * n_experts && w.width == k, weights) ||
        throw(DimensionMismatch("Grouped projection weights for $name"))
    length(x) == k * columns * (per_expert ? topk : 1) ||
        throw(DimensionMismatch("Grouped projection input for $name"))
    if columns >= 256 && m % EXPERT_MMA_ROWS == 0 && k % EXPERT_MMA_DEPTH == 0 &&
       all(w -> weight_format(w) in (Val(:iq3xxs), Val(:iq3s)), weights) &&
       caps.sharedbudget >= EXPERT_MMA_BYTES && prompt_mma_available(g.dev)
        return grouped_prompt_mma!(g, out, weights, x, grids, order, offsets; name, per_expert)
    end
    extent = (128 * cld(m, 128 ÷ sg), n_experts)
    Mantle.dispatch!(g, grouped_projection!,
        (out, map(w -> w.data, weights), x, order, offsets, grids..., Int32(k), Int32(m),
         map(w -> Int32(w.row_stride), weights), map(weight_format, weights), Int32(topk),
         Val(per_expert), Val(sg), Val(columns >= 128 ? 8 : 4)), extent; group=(128,1), name)
end
