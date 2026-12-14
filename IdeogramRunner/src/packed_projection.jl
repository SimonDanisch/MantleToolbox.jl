using JSON3, LinearAlgebra, Random, Statistics
using Mantle, MantleBLAS
import KernelInterface as KI

const MB = MantleBLAS
const QKV = "layers.0.attention.qkv.weight"
const NF4_BLOCK = 64
const NF4_RUN = 8

"One thread reads eight weights from each half of a 64-weight block."
struct NF4Copy end

@inline function nf4_word(word, scale, codebook)
    # bitsandbytes puts the first weight in the high nibble of each byte.
    ntuple(Val(2)) do group
        ntuple(Val(4)) do lane
            offset = 8 * (2 * (group - 1) + ((lane - 1) >> 1)) + (isodd(lane) ? 4 : 0)
            code = Int32((word >> offset) & UInt32(0x0f))
            value = scale * @inbounds(codebook[code + Int32(1)])
            # Use the same narrowing pattern as Q4_K's matrix staging. The
            # checkpoint reader verifies the inputs to this product are finite.
            VecElement(Float16(ifelse(value == value, value, 0f0)))
        end
    end
end

@inline function (::NF4Copy)(arrays, row, key, k)
    words, scales, codebook = arrays
    index = row * k + key
    @inbounds begin
        scale = scales[(index >> 6) + Int32(1)]
        word = (index >> 3) + Int32(1)
        low = nf4_word(words[word], scale, codebook)
        high = nf4_word(words[word + Int32(4)], scale, codebook)
    end
    return (low..., high...)
end

function read_nf4_projection(snapshot; key = QKV)
    dir = joinpath(snapshot, "transformer")
    index = JSON3.read(read(joinpath(dir, "diffusion_pytorch_model.safetensors.index.json"), String))
    state_key = key * ".quant_state.bitsandbytes__nf4"
    scale_key = key * ".absmax"
    code_key = key * ".quant_map"
    tensors = Dict{String,Vector{UInt8}}()
    for (shard, keys) in group_shards(index.weight_map, (key, state_key, scale_key, code_key))
        open(joinpath(dir, shard)) do io
            header_bytes = Int(ltoh(read(io, UInt64)))
            header = JSON3.read(read(io, header_bytes))
            for name in keys
                start, stop = header[name].data_offsets
                seek(io, sizeof(UInt64) + header_bytes + start)
                tensors[name] = read(io, stop - start)
            end
        end
    end
    state = JSON3.read(tensors[state_key])
    state.quant_type == "nf4" && state.blocksize == NF4_BLOCK || error("Expected 64-weight NF4 blocks")
    m, k = Int.(state.shape)
    k % NF4_BLOCK == 0 || error("The reduction axis must contain whole NF4 blocks")
    bytes = tensors[key]
    scales = reinterpret(Float32, tensors[scale_key])
    codebook = reinterpret(Float32, tensors[code_key])
    length(bytes) == m * k ÷ 2 && length(scales) == m * k ÷ NF4_BLOCK && length(codebook) == 16 ||
        error("Invalid NF4 projection storage")
    all(s -> isfinite(s) && s >= 0f0, scales) && all(c -> -1f0 <= c <= 1f0, codebook) ||
        error("Invalid NF4 scales or codebook")
    return (; bytes, scales, codebook, m, k)
end

function group_shards(weight_map, keys)
    shards = Dict{String,Vector{String}}()
    for key in keys
        push!(get!(Vector{String}, shards, weight_map[key]), key)
    end
    return shards
end

function dense_fp16(w)
    # Independent byte-wise reference in the checkpoint's row-major layout.
    result = Matrix{Float16}(undef, w.k, w.m)
    @inbounds for i in eachindex(w.bytes)
        packed = w.bytes[i]
        scale = w.scales[(i - 1) ÷ (NF4_BLOCK ÷ 2) + 1]
        result[2i - 1] = Float16(scale * w.codebook[(packed >> 4) + 1])
        result[2i] = Float16(scale * w.codebook[(packed & 0x0f) + 1])
    end
    return result
end

function resident_ms(device, launches; rounds = 7, reps = 8)
    samples = map(1:rounds) do _
        start = time_ns()
        for _ in 1:reps
            MB.launch!(device, launches)
        end
        KI.synchronize(device)
        return (time_ns() - start) / (1e6 * reps)
    end
    return median(samples)
end

"""
    probe_nf4(snapshot, device; columns=(64, 1024), key=QKV, benchmark=true, rows=nothing)

Run the NF4 projection through MantleBLAS's block-packed GEMM and compare it with
the same weights decoded to FP16. `columns` selects the activation widths and
`rows` can limit the projection to its first output channels for a smoke test.
Requires the MantleBLAS working tree that provides `BlockPackedWeights`.
"""
function probe_nf4(snapshot, device; columns = (64, 1024), key = QKV, benchmark = true, rows = nothing)
    w = read_nf4_projection(snapshot; key)
    if rows !== nothing
        0 < rows <= w.m || error("Invalid row count for $(w.m)-row projection")
        w = merge(w, (; m = rows, bytes = w.bytes[1:(rows * w.k ÷ 2)],
                      scales = w.scales[1:(rows * w.k ÷ NF4_BLOCK)]))
    end
    packed = MB.BlockPackedWeights((Mantle.devicearray(device, reinterpret(UInt32, w.bytes)),
                                   Mantle.devicearray(device, w.scales),
                                   Mantle.devicearray(device, w.codebook)),
                                   NF4Copy(), (w.m, w.k), (NF4_RUN, NF4_BLOCK), :nf4)
    dense = dense_fp16(w)
    dense_gpu = transpose(Mantle.devicearray(device, dense))
    rng = MersenneTwister(46)
    nf4_bytes = sum(x -> length(x) * sizeof(eltype(x)), (w.bytes, w.scales, w.codebook))
    println((; device = Mantle.devicename(device), key, shape = (w.m, w.k), nf4_bytes, fp16_bytes = sizeof(dense)))
    return map(columns) do n
        host_b = Float16.(randn(rng, Float32, w.k, n))
        b = Mantle.devicearray(device, host_b)
        packed_c = Mantle.devicearray(device, Float32, w.m, n)
        dense_c = similar(packed_c)
        packed_choice = MB.block_packed_execution(device, packed_c, packed, b)
        packed_choice === nothing && error("MantleBLAS did not derive an NF4 tile for $(w.m) × $n × $(w.k)")
        dense_choice = MB.selectexecution(device, dense_c, dense_gpu, b, w.m, n, w.k)
        MB.gemm!(packed_c, packed, b; ranking = (packed_choice,))
        MB.gemm!(dense_c, dense_gpu, b; ranking = (dense_choice,))
        KI.synchronize(device)
        actual = Array(packed_c)
        expected = Array(dense_c)
        cpu = transpose(Float32.(dense[:, 1:min(16, w.m)])) * Float32.(host_b[:, 1:min(16, n)])
        cpu_rel = norm(actual[axes(cpu, 1), axes(cpu, 2)] - cpu) / norm(cpu)
        maxabs = maximum(abs, actual - expected)
        relative = norm(actual - expected) / norm(expected)
        relative < 5f-5 && cpu_rel < 5f-5 || error("NF4 projection mismatch: $relative vs FP16 GPU, $cpu_rel vs CPU")
        packed_tile = MB.plan_tile(packed_choice.config)
        dense_tile = MB.plan_tile(dense_choice.config)
        nf4_ms = benchmark ? resident_ms(device, MB.gemm_launches(packed_choice, packed_c, packed, b; device)) : missing
        fp16_ms = benchmark ? resident_ms(device, MB.gemm_launches(dense_choice, dense_c, dense_gpu, b; device)) : missing
        result = (; columns = n, maxabs, relative, cpu_rel, nf4_ms, fp16_ms,
                  nf4_tile = (MB.bm(packed_tile), MB.bn(packed_tile), MB.bk(packed_tile)),
                  fp16_tile = (MB.bm(dense_tile), MB.bn(dense_tile), MB.bk(dense_tile)),
                  nf4_splits = packed_choice.splits, fp16_splits = dense_choice.splits)
        println(result)
        return result
    end
end
