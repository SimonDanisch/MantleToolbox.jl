struct PackedAssets <: AbstractAssets
    snapshot::String
    parts::Vector{String}
end

function packedartifact(name)
    return @artifact_str("$(name)")
end

function int8assets(variant)
    variant == "4B" || throw(ArgumentError("The FLUX INT8 artifact is available for the 4B variant"))
    root = packedartifact("fluxklein4b-int8")
    manifest = JSON3.read(read(joinpath(root, "checkpoint.json")))
    manifest.version == 1 || error("Unsupported FLUX checkpoint format")
    parts = [joinpath(packedartifact("fluxklein4b-int8-p$i"), "fluxklein4b-int8-p$i.bin")
             for i in 1:Int(manifest.parts)]
    return PackedAssets(root, parts)
end

const PACKED_DTYPES = Dict(string(T) => T for T in values(DNNKernels.DTYPES))

function packedarray(a::PackedAssets, entry; mapped::Bool=true)
    T = PACKED_DTYPES[String(entry.dtype)]
    dims = Tuple(Int.(entry.shape))
    isempty_array = any(iszero, dims)
    isempty_array && return Array{T}(undef, dims)
    return open(a.parts[Int(entry.part)], "r") do io
        offset = Int(entry.offset)
        mapped && return mmap(io, Array{T,length(dims)}, dims, offset)
        seek(io, offset)
        return read!(io, Array{T}(undef, dims))
    end
end

function uploadpackedweight(device, a, entry)
    arrays = Any[]
    try
        for item in entry.arrays
            push!(arrays, toback(device, packedarray(a, item; mapped=false)))
        end
        return haskey(entry, :rows) ? DNNKernels.QInt8Matrix(arrays..., Int(entry.rows)) : only(arrays)
    catch
        foreach(DNNKernels.releasedevice!, arrays)
        rethrow()
    end
end

function packedmodel(a::PackedAssets, component, backend)
    dir = joinpath(a.snapshot, component)
    info = JSON3.read(read(joinpath(dir, "model.json")))
    graphs = Dict(String(name) => loadgraph(joinpath(dir, "$name.json")) for name in info.graphs)
    device = Mantle.todevice(backend)
    weights = Dict{String,Any}()
    # A browser file mapping copies its bytes into linear memory. Upload each
    # packed weight as it is read so a component never needs a full host copy.
    try
        for (key, entry) in pairs(info.weights)
            weights[String(key)] = uploadpackedweight(device, a, entry)
        end
    catch
        DNNKernels.releaseweights!(weights)
        DNNKernels.trimpool!(device)
        rethrow()
    end
    return DNNKernels.preparedmodel(graphs, weights; backend=device), info
end

struct PackedEmbedding <: AbstractMatrix{UInt16}
    path::String
    offset::Int
    dims::Tuple{Int,Int}
end

Base.size(e::PackedEmbedding) = e.dims

function Base.getindex(e::PackedEmbedding, i::Int, j::Int)
    checkbounds(e, i, j)
    open(e.path, "r") do io
        seek(io, e.offset + sizeof(UInt16) * ((j - 1) * size(e, 1) + i - 1))
        return read(io, UInt16)
    end
end

function Base.getindex(e::PackedEmbedding, ::Colon, columns::UnitRange{Int})
    checkbounds(e, :, columns)
    result = Matrix{UInt16}(undef, size(e, 1), length(columns))
    isempty(result) && return result
    open(e.path, "r") do io
        seek(io, e.offset + sizeof(UInt16) * (first(columns) - 1) * size(e, 1))
        read!(io, result)
    end
    return result
end

function fill_prompt_embeddings!(embeds, table::PackedEmbedding, ids)
    hidden, vocab = size(table)
    bits = Vector{UInt16}(undef, hidden)
    first_position = Dict{Int,Int}()
    open(table.path, "r") do io
        for (p, id) in enumerate(ids)
            0 <= id < vocab || throw(ArgumentError("token id $id is outside the vocabulary"))
            previous = get(first_position, id, 0)
            if previous == 0
                seek(io, table.offset + sizeof(UInt16) * id * hidden)
                read!(io, bits)
                @inbounds for i in 1:hidden
                    embeds[i, p, 1] = Float16(bf16(bits[i]))
                end
                first_position[id] = p
            else
                copyto!(view(embeds, :, p, 1), view(embeds, :, previous, 1))
            end
        end
    end
    return embeds
end

function FluxEncoder(a::PackedAssets; backend=Mantle.defaultbackend(), quantize=false, quantcache=nothing)
    quantcache === nothing || throw(ArgumentError("The INT8 checkpoint is already packed"))
    cfg = config(a, "text_encoder")
    cos, sin = qwen3rope(TEXT_TOKENS, Int(cfg.head_dim), Float64(cfg.rope_theta))
    tokenizer = QwenTokenizer(joinpath(a.snapshot, "tokenizer"))
    model, info = packedmodel(a, "text_encoder", backend)
    entry = info.embedding
    embed = PackedEmbedding(a.parts[Int(entry.part)], Int(entry.offset), Tuple(Int.(entry.shape)))
    return FluxEncoder(model, tokenizer, embed, cos, sin, backend)
end

function FluxTransformer(a::PackedAssets; backend=Mantle.defaultbackend(), quantize=false, quantcache=nothing)
    quantcache === nothing || throw(ArgumentError("The INT8 checkpoint is already packed"))
    cfg = config(a, "transformer")
    model, _ = packedmodel(a, "transformer", backend)
    return FluxTransformer(model, Int(cfg.in_channels), Tuple(Int.(cfg.axes_dims_rope)), Float64(cfg.rope_theta), backend)
end

function FluxVAE(a::PackedAssets; backend=Mantle.defaultbackend())
    cfg = config(a, "vae")
    model, info = packedmodel(a, "vae", backend)
    return FluxVAE(model, Float32.(info.mean), Float32.(info.std), Int(cfg.latent_channels), backend)
end
