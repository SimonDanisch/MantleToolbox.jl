"""Generate and edit images with the original Ideogram 4.6 Dev NF4 weights on Mantle."""
module IdeogramRunner

using ColorTypes, FixedPointNumbers, JSON3, PNGFiles
using LazyArtifacts
using LinearAlgebra, Random
import DNNKernels as DK
import KernelInterface as KI
import Mantle as M
import MantleBLAS as BLAS
using QwenTokenizers: QwenTokenizer, encode, bytemap

export Resident512, generate

# Keep the checkpoint decoder shared with the verified projection benchmark.
module Packed
include("packed_projection.jl")
end

const ASSET_DIR = normpath(joinpath(@__DIR__, "..", "assets"))

const TAP_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
const BLOCK = 64
const RUN = 8

function load_tokenizer(snapshot)
    j = JSON3.read(read(joinpath(snapshot, "tokenizer", "tokenizer.json"), String))
    vocab = Dict{String,Int}(String(k) => Int(v) for (k,v) in pairs(j.model.vocab))
    ranks = Dict{Tuple{String,String},Int}()
    for (i,pair) in enumerate(j.model.merges)
        parts = pair isa AbstractString ? split(pair, ' '; limit=2) : pair
        ranks[(String(parts[1]), String(parts[2]))] = i
    end
    special = Pair{String,Int}[String(t.content) => Int(t.id) for t in j.added_tokens]
    sort!(special; by = p -> (-ncodeunits(first(p)), first(p)))
    for (token, id) in special
        vocab[token] = id
    end
    enc, dec = bytemap()
    return QwenTokenizer(Dict(v => k for (k,v) in vocab), vocab, ranks, special, enc, dec)
end

load_tokenizer(::Nothing) = load_tokenizer(artifact"ideogram46-nf4")

function prompt_ids(tk::QwenTokenizer, prompt; editing=false)
    prefix = "<|im_start|>user\n$prompt<|im_end|>\n"
    ids = encode(tk, editing ? prefix : prefix * "<|im_start|>assistant\n")
    length(ids) <= 2048 || throw(ArgumentError("Ideogram accepts up to 2048 prompt tokens"))
    return ids
end
prompt_ids(snapshot::Union{Nothing,AbstractString}, prompt) = prompt_ids(load_tokenizer(snapshot), prompt)

function checkpoint(snapshot::AbstractString, component, stem)
    path = joinpath(snapshot, component)
    index = joinpath(path, stem * ".safetensors.index.json")
    shards = if isfile(index)
        unique(String.(values(JSON3.read(read(index, String)).weight_map)))
    else
        [stem * ".safetensors"]
    end
    return read_shards(joinpath.(path, sort!(shards)))
end

read_shards(paths) = merge((DK.readsafetensors(path; mmap=true) for path in paths)...)

function checkpoint(::Nothing, component, stem)
    component == "vae" && return DK.readsafetensors(
        joinpath(artifact"ideogram46-nf4", "vae.safetensors"); mmap=true)
    paths = if component == "text_encoder"
        (artifact"ideogram46-nf4-text-1", artifact"ideogram46-nf4-text-2",
         artifact"ideogram46-nf4-text-3", artifact"ideogram46-nf4-text-4")
    else
        (artifact"ideogram46-nf4-dit-1", artifact"ideogram46-nf4-dit-2",
         artifact"ideogram46-nf4-dit-3", artifact"ideogram46-nf4-dit-4")
    end
    return read_shards(joinpath.(paths, "weights.safetensors"))
end

half(x::UInt16) = Float16(reinterpret(Float32, UInt32(x) << 16))
half(x::AbstractFloat) = Float16(x)

struct Weights
    dev::M.Device
    raw::Dict{String,Any}
    buffers::Dict{Tuple{String,Bool},Any}
    host_codebook::Vector{Float32}
    codebook::M.Buffer
end

function Weights(dev, raw)
    key = first(k for k in keys(raw) if endswith(k, ".quant_map"))
    table = vec(collect(raw[key]))
    return Weights(dev, raw, Dict{Tuple{String,Bool},Any}(), table, M.Buffer(dev, table))
end

function weight(w::Weights, key; matrix=false)
    return get!(w.buffers, (key, matrix)) do
        raw = w.raw[key]
        qkey = key * ".quant_state.bitsandbytes__nf4"
        if matrix && haskey(w.raw, qkey)
            state = JSON3.read(vec(w.raw[qkey]))
            m, k = Int.(state.shape)
            scales = vec(w.raw[key * ".absmax"])
            table = vec(w.raw[key * ".quant_map"])
            state.quant_type == "nf4" && state.blocksize == BLOCK && k % BLOCK == 0 &&
                length(raw) == m * k ÷ 2 && length(scales) == m * k ÷ BLOCK && length(table) == 16 ||
                error("Invalid NF4 matrix $key")
            all(s -> isfinite(s) && s >= 0f0, scales) && all(c -> -1f0 <= c <= 1f0, table) ||
                error("Invalid NF4 scales or codebook in $key")
            words = M.Buffer(w.dev, collect(reinterpret(UInt32, vec(raw))))
            scales_gpu = M.Buffer(w.dev, scales)
            # The weights in this checkpoint share one table. Validate against
            # its stored contents before sharing the device allocation.
            codebook = table == w.host_codebook ? w.codebook : M.Buffer(w.dev, table)
            return BLAS.BlockPackedWeights((words, scales_gpu, codebook), Packed.NF4Copy(),
                                          (m,k), (RUN,BLOCK), :nf4)
        else
            dense = half.(raw)
            return M.Buffer(w.dev, matrix ? permutedims(dense, (2,1)) : dense)
        end
    end
end

temporary(g, T, dims...) = M.Transient.Buffer(g, T, dims)

function linear(g, w, layer, x; epi=identity, out=nothing)
    a = weight(w, layer * ".weight"; matrix=true)
    y = out === nothing ? temporary(g, Float16, size(a,1), size(x,2)) : out
    bias = haskey(w.raw, layer * ".bias") ? weight(w, layer * ".bias") : nothing
    BLAS.gemm_dispatch!(g, y, a, x; name=layer, bias, epi)
    return y
end

@inline silu(x) = x / (1f0 + exp(-x))

function rms(g, x, gain, name; width=size(x,1), eps=1f-6)
    out = temporary(g, Float16, size(x)...)
    groups = length(x) ÷ width
    r = temporary(g, Float32, groups)
    sg = M.caps(g.dev).subgroup
    row = DK.layernormwg(width)
    if sg > 0 && row <= sg && sg % row == 0
        args = (out, r, x, gain, Int32(width), Int32(groups), eps, Val(sg), Val(row), Val(true))
        M.dispatch!(g, DK.rmsnorm_shfl_kernel!, args, cld(groups, sg ÷ row) * sg; group=sg, name)
    else
        args = (out, r, x, gain, Int32(width), eps, Val(true))
        M.dispatch!(g, DK.rmsnorm_kernel!, args, groups * DK.LN_WG; group=DK.LN_WG, name)
    end
    return out
end

function pointwise!(out, f, input, n)
    i = Int32(KI.get_global_id().x)
    i <= n && (@inbounds out[i] = f(map(x -> Float32(x[i]), input)...))
    return nothing
end

function pointwise(g, f, input, dims, name; out=temporary(g, Float16, dims...))
    M.dispatch!(g, pointwise!, (out, f, input, Int32(length(out))), length(out); group=256, name)
    return out
end

function rope_tables(head, theta, pos; sections=nothing)
    cosines = Matrix{Float16}(undef, head ÷ 2, size(pos,2))
    sines = similar(cosines)
    for token in axes(pos,2), i in 0:(head ÷ 2 - 1)
        axis = if sections !== nothing && i % 3 != 0 && i < 3 * sections[1 + i % 3]
            1 + i % 3
        else
            1
        end
        phase = Float32(pos[axis,token]) * inv(Float32(theta) ^ (Float32(2i) / head))
        s, c = sincos(phase)
        cosines[i+1,token] = c
        sines[i+1,token] = s
    end
    return cosines, sines
end

# The head norm uses one subgroup. The store applies split-half RoPE and puts
# Q/K/V directly in the tiled attention layout, expanding GQA K/V as needed.
function heads!(out, input, gain, cs, sn, row_offset, rows, nt,
                ::Val{D}, ::Val{H}, ::Val{KH}, ::Val{SG}, ::Val{ROTATE}, eps) where {D,H,KH,SG,ROTATE}
    group = Int32(KI.get_group_id().x) - Int32(1)
    lane = Int32(KI.get_local_id().x) - Int32(1)
    token = group % nt
    head = group ÷ nt
    source_head = head ÷ Int32(H ÷ KH)
    base = token * rows + source_head * Int32(D) + row_offset
    dst = group * Int32(D)
    if ROTATE
        s = 0f0
        @inbounds for d in lane:Int32(SG):Int32(D-1)
            x = Float32(input[base+d+1])
            s = muladd(x,x,s)
        end
        r = inv(sqrt(KI.sub_group_reduce(+,s) / Float32(D) + eps))
        @inbounds for j in lane:Int32(SG):Int32(D÷2-1)
            x = Float32(Float16(Float32(input[base+j+1]) * r * Float32(gain[j+1])))
            y = Float32(Float16(Float32(input[base+j+Int32(D÷2)+1]) * r * Float32(gain[j+Int32(D÷2)+1])))
            c, s = Float32(cs[token*Int32(D÷2)+j+1]), Float32(sn[token*Int32(D÷2)+j+1])
            out[dst+j+1] = muladd(x,c,-y*s)
            out[dst+j+Int32(D÷2)+1] = muladd(y,c,x*s)
        end
    else
        @inbounds for j in lane:Int32(SG):Int32(D-1)
            out[dst+j+1] = input[base+j+1]
        end
    end
    return nothing
end

function prepare_heads(g, x, gain, rope, d, h, kh, name; offset=0, rotate=true, eps=1f-6)
    nt = size(x,2)
    out = temporary(g, Float16, d, nt, h)
    sg = M.caps(g.dev).subgroup
    args = (out, x, gain, rope..., Int32(offset), Int32(size(x,1)), Int32(nt),
            Val(d), Val(h), Val(kh), Val(sg), Val(rotate), eps)
    M.dispatch!(g, heads!, args, nt*h*sg; group=sg, name)
    return out
end

function flatten_heads!(out, input, d, nt, h, n, start)
    i = Int32(KI.get_global_id().x) - Int32(1)
    if i < n
        token = i ÷ (d*h) + start
        col = i % (d*h)
        @inbounds out[i+1] = input[col%d + d*(token+nt*(col÷d)) + 1]
    end
    return nothing
end

function attention(g, q, k, v, name; mask=nothing)
    d, nt, h = size(q)
    out = temporary(g, Float16, d, nt, h)
    BLAS.attention_dispatch!(g, out, q, k, v; name, mask) === nothing &&
        error("No generated attention plan for $name with $(size(q))")
    flat = temporary(g, Float16, d*h, nt)
    M.dispatch!(g, flatten_heads!, (flat, out, Int32(d), Int32(nt), Int32(h), Int32(length(out)), Int32(0)),
                length(out); group=256, name=name*".flatten")
    return flat
end

function tap!(dst, src, hidden, taps, tap, n)
    i = Int32(KI.get_global_id().x)-Int32(1)
    i < n && (@inbounds dst[i÷hidden*hidden*taps + i%hidden*taps + tap] = src[i+1])
    return nothing
end

function record(g)
    p = M.Plan(g)
    M.record!(p)
    return p
end

function text_graph!(g, w, x, mask, rope; layers=36)
    nt = size(x,2)
    hidden = 4096
    retained = M.Buffer(g.dev, Float16, (hidden*length(TAP_LAYERS), nt))
    for l in 0:layers-1
        p = "language_model.layers.$l"
        nx = rms(g, x, weight(w, p*".input_layernorm.weight"), p*".rms")
        q = linear(g,w,p*".self_attn.q_proj",nx)
        k = linear(g,w,p*".self_attn.k_proj",nx)
        v = linear(g,w,p*".self_attn.v_proj",nx)
        q = prepare_heads(g,q,weight(w,p*".self_attn.q_norm.weight"),rope,128,32,32,p*".q_rope")
        k = prepare_heads(g,k,weight(w,p*".self_attn.k_norm.weight"),rope,128,32,8,p*".k_rope")
        v = prepare_heads(g,v,rope[1],rope,128,32,8,p*".v_heads"; rotate=false)
        a = attention(g,q,k,v,p*".attention"; mask)
        a = linear(g,w,p*".self_attn.o_proj",a)
        x = pointwise(g,+,(x,a),size(x),p*".attention_residual")
        nx = rms(g,x,weight(w,p*".post_attention_layernorm.weight"),p*".mlp_norm")
        gate = linear(g,w,p*".mlp.gate_proj",nx; epi=silu)
        up = linear(g,w,p*".mlp.up_proj",nx)
        ff = pointwise(g,*,(gate,up),size(up),p*".swiglu")
        ff = linear(g,w,p*".mlp.down_proj",ff)
        x = pointwise(g,+,(x,ff),size(x),p*".mlp_residual")
        tap = findfirst(==(l), TAP_LAYERS)
        if tap !== nothing
            args = (retained, x, Int32(hidden), Int32(length(TAP_LAYERS)), Int32(tap), Int32(length(x)))
            M.dispatch!(g, tap!, args, length(x); group=256, name=p*".tap")
        end
    end
    return retained
end

function qwen(dev, snapshot, ids; layers=36)
    w = Weights(dev, checkpoint(snapshot, "text_encoder", "model"))
    nt = length(ids)
    x = M.Buffer(dev, half.(w.raw["language_model.embed_tokens.weight"][:, ids .+ 1]))
    mask = M.Buffer(dev, Float16[k <= q ? 0 : -Inf for k in 1:nt, q in 1:nt])
    rope = map(x -> M.Buffer(dev,x), rope_tables(128, 5_000_000, reshape(0:nt-1, 1, :)))
    g = M.Graph(dev)
    retained = text_graph!(g,w,x,mask,rope;layers)
    p = record(g)
    M.run!(p)
    KI.synchronize(dev)
    M.free!(p)
    return retained
end

function normal_quantile(p)
    p == 0 && return -Inf
    p == 1 && return Inf
    lo, hi = -10.0, 10.0
    for _ in 1:55
        mid = (lo + hi) / 2
        cdf = ccall((:erfc, Base.Math.libm), Float64, (Float64,), -mid / sqrt(2)) / 2
        if cdf < p
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

function schedule(height, width, steps)
    mean = 1.25 + 0.25 * log((height * width) / 512^2)
    low, high = inv(1 + exp(9)), inv(1 + exp(-7.5))
    time = Float32[clamp(inv(1 + exp(mean + 2.25*normal_quantile(Float64(p)))), low, high)
                   for p in range(1f0, 0f0; length=steps+1)]
    return time[1:end-1], diff(time)
end

function timestep_input(time, dim)
    result = Matrix{Float16}(undef,dim,length(time))
    for (col,t) in enumerate(time), i in 0:(dim÷2-1)
        z = (1f4*Float32(t)) * exp(-Float32(i) * (log(1f4) / (dim÷2-1)))
        s,c = sincos(z)
        result[i+1,col] = s
        result[i+dim÷2+1,col] = c
    end
    return result
end

function declare_modulation!(g,w,time,layers)
    t = M.Buffer(w.dev, timestep_input(time, 4608))
    t = linear(g,w,"t_embedding.mlp_in",t; epi=silu)
    t = linear(g,w,"t_embedding.mlp_out",t)
    t = linear(g,w,"adaln_proj",t; epi=silu)
    mods = map(0:layers-1) do l
        m = M.Buffer(w.dev, Float16, (4608*4, length(time)))
        linear(g,w,"layers.$l.adaln_modulation",t; out=m)
    end
    t = pointwise(g,silu,(t,),size(t),"final_layer.silu")
    final = M.Buffer(w.dev, Float16, (4608, length(time)))
    linear(g,w,"final_layer.adaln_modulation",t; out=final)
    return mods,final
end

function declare_text_projection!(g,w,retained)
    text = M.Buffer(w.dev, Float16, (4608, size(retained,2)))
    norm = rms(g,retained,weight(w,"llm_cond_norm.weight"),"llm_cond_norm")
    linear(g,w,"llm_cond_proj",norm; out=text)
    return text
end

function prepare_condition(w, retained, time, layers)
    g = M.Graph(w.dev)
    mods,final = declare_modulation!(g,w,time,layers)
    text = declare_text_projection!(g,w,retained)
    M.runonce!(g)
    KI.synchronize(w.dev)
    return text, mods, final
end

function make_sequence!(out, text, image, indicators, ref, width, ntext, n)
    i = Int32(KI.get_global_id().x)-Int32(1)
    if i < n
        is_image = i >= width*ntext
        @inbounds begin
            x = is_image ? image[i-width*ntext+1] : text[i+1]
            feat = i % width + 1
            v = Float16(Float32(x) + Float32(indicators[feat + is_image*width]))
            out[i+1] = Float32(v) + Float32(ref[feat])
        end
    end
    return nothing
end

function make_reference_sequence!(out,text,ref,image,ie,re,counts,width,ntext,nref,n)
    i = Int32(KI.get_global_id().x)-Int32(1)
    if i < n
        token = i ÷ width
        channel = i % width + 1
        image_start = ntext+nref
        is_image = token >= image_start
        @inbounds begin
            is_ref = ntext <= token < ntext+counts[2]
            x = if is_image
                image[i-width*image_start+1]
            elseif is_ref
                ref[i-width*ntext+1]
            elseif counts[1] <= token < ntext
                text[i+1]
            else
                Float16(0)
            end
            v = Float16(Float32(x)+Float32(ie[channel+is_image*width]))
            out[i+1] = Float32(v)+Float32(re[channel+is_ref*width])
        end
    end
    return nothing
end

function adaptive!(out, norm, residual, mod, step, width, stride, shift, n, ::Val{GATE}) where {GATE}
    i = Int32(KI.get_global_id().x)-Int32(1)
    if i < n
        @inbounds begin
            u = Float32(mod[(step[1]-1)*stride + shift + i%width + 1])
            x = Float32(norm[i+1])
            out[i+1] = GATE ? Float32(residual[i+1]) + Float32(Float16(x*tanh(u))) : x*Float32(Float16(1f0+u))
        end
    end
    return nothing
end

function adaptive(g, norm, residual, mod, step, shift, gate, name)
    out = temporary(g, Float16, size(norm)...)
    args = (out, norm, residual, mod, step, Int32(size(out,1)), Int32(size(mod,1)),
            Int32(shift), Int32(length(out)), Val(gate))
    M.dispatch!(g, adaptive!, args, length(out); group=256, name)
    return out
end

function euler!(z, v, delta, step, n)
    i = Int32(KI.get_global_id().x)
    i <= n && (@inbounds z[i] = muladd(Float32(v[i]), delta[step[1]], z[i]))
    return nothing
end

function advance!(step)
    @inbounds step[1] += Int32(1)
    return nothing
end

function sampler_graph(dev, w, text, mods, finalmod, z, delta, gh, gw;
                       rope=nothing, step=M.Buffer(dev,Int32[1]), reference=nothing)
    g = M.Graph(dev)
    ntext = size(text,2)
    nimg = size(z,2)
    nref = reference === nothing ? 0 : size(reference.tokens,2)
    nt = ntext+nref+nimg
    width = 4608
    if rope === nothing
        positions = Matrix{Int32}(undef,3,nt)
        for j in 1:ntext
            positions[:,j] .= j-1
        end
        for row in 0:gh-1, col in 0:gw-1
            positions[:,ntext+row*gw+col+1] .= (65536,65536+row,65536+col)
        end
        rope = map(x -> M.Buffer(dev,x), rope_tables(256,5_000_000,positions;sections=(24,20,20)))
    end
    deltas = M.Buffer(dev, delta)
    input = pointwise(g,identity,(z,),size(z),"latents.to_half")
    image = linear(g,w,"input_proj",input)
    x = temporary(g,Float16,width,nt)
    mask = nothing
    if reference === nothing
        args = (x, text, image, weight(w,"embed_image_indicator.weight"), weight(w,"reference_latent_indicator.weight"),
                Int32(width), Int32(ntext), Int32(length(x)))
        M.dispatch!(g,make_sequence!,args,length(x);group=256,name="pack_sequence")
    else
        projected = linear(g,w,"ref_latent_proj",reference.tokens)
        args = (x,text,projected,image,weight(w,"embed_image_indicator.weight"),weight(w,"reference_latent_indicator.weight"),
                reference.counts,Int32(width),Int32(ntext),Int32(nref),Int32(length(x)))
        M.dispatch!(g,make_reference_sequence!,args,length(x);group=256,name="pack_sequence")
        mask = reference.mask
    end
    for (i,mod) in enumerate(mods)
        p = "layers.$(i-1)"
        nx = rms(g,x,weight(w,p*".attention_norm1.weight"),p*".attention_norm1";eps=1f-5)
        nx = adaptive(g,nx,nx,mod,step,0,false,p*".attention_scale")
        qkv = linear(g,w,p*".attention.qkv",nx)
        q = prepare_heads(g,qkv,weight(w,p*".attention.norm_q.weight"),rope,256,18,18,p*".q_rope";eps=1f-5)
        k = prepare_heads(g,qkv,weight(w,p*".attention.norm_k.weight"),rope,256,18,18,p*".k_rope";offset=width,eps=1f-5)
        v = prepare_heads(g,qkv,rope[1],rope,256,18,18,p*".v_heads";offset=2width,rotate=false)
        a = attention(g,q,k,v,p*".attention";mask)
        a = linear(g,w,p*".attention.o",a)
        a = rms(g,a,weight(w,p*".attention_norm2.weight"),p*".attention_norm2";eps=1f-5)
        x = adaptive(g,a,x,mod,step,width,true,p*".attention_gate")
        nx = rms(g,x,weight(w,p*".ffn_norm1.weight"),p*".ffn_norm1";eps=1f-5)
        nx = adaptive(g,nx,nx,mod,step,2width,false,p*".mlp_scale")
        gate = linear(g,w,p*".feed_forward.w1",nx;epi=silu)
        up = linear(g,w,p*".feed_forward.w3",nx)
        ff = pointwise(g,*,(gate,up),size(up),p*".swiglu")
        ff = linear(g,w,p*".feed_forward.w2",ff)
        ff = rms(g,ff,weight(w,p*".ffn_norm2.weight"),p*".ffn_norm2";eps=1f-5)
        x = adaptive(g,ff,x,mod,step,3width,true,p*".mlp_gate")
    end
    x = M.viewof(x,(width,nimg);offset=width*(ntext+nref))
    y = temporary(g,Float16,width,nimg)
    means = temporary(g,Float32,nimg)
    rstd = temporary(g,Float32,nimg)
    wg = DK.layernormwg(width)
    args = (y,means,rstd,x,x,x,Int32(width),1f-6,Val(wg),Val(false),Val(false))
    M.dispatch!(g,DK.layernorm_kernel!,args,nimg*wg;group=wg,name="final_layer.norm_final")
    y = adaptive(g,y,y,finalmod,step,0,false,"final_layer.scale")
    v = linear(g,w,"final_layer.linear",y)
    M.dispatch!(g,euler!,(z,v,deltas,step,Int32(length(z))),length(z);group=256,name="euler")
    M.dispatch!(g,advance!,(step,),1;group=1,name="advance_step")
    return g
end

function DK.emitop!(ctx::DK.EmitCtx, op::DK.Op, ::Val{Symbol("ideogram.convolution")})
    x, w = DK.operand(ctx, op.ins[1]), DK.operand(ctx, op.ins[2])
    bias = length(op.ins) >= 3 ? DK.operand(ctx, op.ins[3]) : nothing
    stride = reverse(Tuple(DK.ints(op.attrs["arg3"])))
    pad = reverse(Tuple(DK.ints(op.attrs["arg4"])))
    dilation = reverse(Tuple(DK.ints(op.attrs["arg5"])))
    !op.attrs["arg6"] && op.attrs["arg8"] == 1 || error("Expected a dense decoder convolution")
    act = DK.actfn(Symbol(get(op.attrs,"act","none")))
    return BLAS.conv_dispatch!(ctx.g,DK.dest(ctx),x,w;name=op.id,stride,pad,dilation,bias,epi=act)
end

function DK.emitop!(ctx::DK.EmitCtx, op::DK.Op, ::Val{Symbol("ideogram.attention")})
    q, k, v = map(i -> DK.operand(ctx, op.ins[i]), (1,2,3))
    dst = DK.dest(ctx)
    out = M.viewof(dst,(size(v,1),size(q,2),size(q,3),size(q,4)))
    scale = Float32(get(op.attrs,"scale",1.0))
    BLAS.attention_dispatch!(ctx.g,out,q,k,v;name=op.id,scale) === nothing &&
        error("No generated decoder attention plan for $(size(q))")
    return dst
end

function vae_model(dev,raw,description,metadata)
    weights = Dict{String,Any}()
    for (target,key) in pairs(metadata.weights)
        a = half.(raw[String(key)])
        if occursin("mid.attn_1.",String(target)) && ndims(a) == 2
            a = reshape(a,1,1,size(a)...)
        end
        weights[String(target)] = a
    end
    graph = DK.loadgraph(description)
    model = DK.Model(Dict(graph.name=>graph),weights;device=dev,record=true)
    ops = model.graphs[graph.name].ops
    any(op -> op.aten == "fused.sdpa", ops) || error("Expected one fused VAE attention")
    kernels = Dict("convolution.default"=>"ideogram.convolution", "fused.sdpa"=>"ideogram.attention")
    for (i,op) in pairs(ops)
        kernel = get(kernels,op.aten,nothing)
        kernel === nothing || (ops[i] = DK.Op(op.id,kernel,op.ins,op.out,op.attrs))
    end
    return model
end

function rgb_pixels(img)
    all(isfinite,img) || error("The VAE produced non-finite pixels")
    return [RGB{N0f8}(ntuple(k -> clamp((Float32(img[x,y,k,1])+1f0)*0.5f0,0f0,1f0),3)...)
           for y in axes(img,2), x in axes(img,1)]
end

function decode(dev,snapshot,description,z,gh,gw,output)
    metadata = JSON3.read(read(description,String))
    sc = Float32.(metadata.latent_scale)
    shift = Float32.(metadata.latent_shift)
    latents = Array{Float16}(undef,2gw,2gh,32,1)
    for r in 0:gh-1, c in 0:gw-1, pr in 0:1, pc in 0:1, ch in 1:32
        feature = (2pr+pc)*32 + ch
        latents[2c+pc+1,2r+pr+1,ch,1] = muladd(z[feature,r*gw+c+1],sc[feature],shift[feature])
    end
    raw = checkpoint(snapshot, "vae", "diffusion_pytorch_model")
    model = vae_model(dev,raw,description,metadata)
    img = Array(only(DK.call(model,"ideogram_decoder",M.Buffer(dev,latents);dims=(;))))
    PNGFiles.save(output,rgb_pixels(img))
    return output
end

function denoise(dev,snapshot,retained; size=512,seed=46,steps=12)
    t0 = time()
    w = Weights(dev,checkpoint(snapshot, "transformer", "diffusion_pytorch_model"))
    times,delta = schedule(size,size,steps)
    text,mods,finalmod = prepare_condition(w,retained,times,34)
    gh = gw = size ÷ 16
    z = M.Buffer(dev,randn(MersenneTwister(seed),Float32,128,gh*gw))
    p = record(sampler_graph(dev,w,text,mods,finalmod,z,delta,gh,gw))
    println("Denoiser upload, conditioning and recording: ",round(time()-t0;digits=2)," s")
    for i in 1:steps
        elapsed = @elapsed begin
            M.run!(p)
            KI.synchronize(dev)
        end
        println("Denoising step $i/$steps: ",round(elapsed;digits=3)," s")
    end
    latents = Array(z)
    all(isfinite,latents) || error("The denoiser produced non-finite latents")
    M.free!(p)
    return latents
end

"""Generate a square PNG from the local Ideogram 4.6 Dev NF4 snapshot."""
function generate(dev,snapshot,prompt,output; size=512,seed=46,decoder=joinpath(ASSET_DIR,"decoder-$size.json"))
    256 <= size <= 4096 && size % 16 == 0 || throw(ArgumentError("Invalid square image size $size"))
    isfile(decoder) || throw(ArgumentError("Missing VAE graph $decoder"))
    tuning = joinpath(ASSET_DIR,"ada-nf4-tuning.toml")
    isfile(tuning) && BLAS.load_tuning!(tuning)
    t0 = time()
    ids = prompt_ids(snapshot,prompt)
    println("Prompt tokens: ",length(ids))
    retained = qwen(dev,snapshot,ids)
    println("Text encoder (including startup): ",round(time()-t0;digits=2)," s")
    latents = denoise(dev,snapshot,retained;size,seed)
    gh = gw = size ÷ 16
    t0 = time()
    path = decode(dev,snapshot,decoder,latents,gh,gw,output)
    println("VAE (including startup): ",round(time()-t0;digits=2)," s")
    return path
end

include("resident512.jl")

include("demo.jl")

end # module
