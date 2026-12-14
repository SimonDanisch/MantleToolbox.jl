const APP_SIDE = 512
const APP_PROMPT = 256
const REF_MIN_SIDE = 256
const REF_GRID = APP_SIDE ÷ 32
const REF_TOKENS = REF_GRID^2
const OUTPUT_GRID = APP_SIDE ÷ 16
const OUTPUT_TOKENS = OUTPUT_GRID^2
const APP_CONTEXT = APP_PROMPT + 2REF_TOKENS + OUTPUT_TOKENS

function gather_prompt!(out,table,ids,width,n)
    i = Int32(KI.get_global_id().x)-Int32(1)
    if i < n
        token,channel = divrem(i,width)
        @inbounds begin
            row = ids[token+1]
            out[i+1] = row < 0 ? Float16(0) : table[row*width+channel+1]
        end
    end
    return nothing
end

function pack_reference!(out,moments,scale,shift,offset,width,height)
    i = Int32(KI.get_global_id().x)-Int32(1)
    if i < Int32(512)*width*height
        patch, feature = divrem(i,Int32(512))
        pr,pc = divrem(feature÷Int32(32),Int32(4))
        ch = feature%Int32(32)
        row,col = divrem(patch,width)
        x,y = Int32(4)*col+pc,Int32(4)*row+pr
        stats = Int32(32)*(Int32(2)*(pr%Int32(2))+pc%Int32(2))+ch+1
        stride = Int32(4)*width
        @inbounds begin
            value = Float32(moments[x+stride*(y+Int32(4)*height*ch)+1])
            out[i+offset[1]*Int32(512)+1] = (value-shift[stats])/scale[stats]
        end
    end
    return nothing
end

function unpack_output!(out,z,scale,shift)
    i = Int32(KI.get_global_id().x)-Int32(1)
    side = Int32(APP_SIDE÷8)
    if i < side*side*Int32(32)
        ch,xy = divrem(i,side*side)
        y,x = divrem(xy,side)
        feature = Int32(32)*(Int32(2)*(y%Int32(2))+x%Int32(2))+ch
        token = (y÷Int32(2))*Int32(OUTPUT_GRID)+x÷Int32(2)
        @inbounds out[i+1] = muladd(z[128token+feature+1],scale[feature+1],shift[feature+1])
    end
    return nothing
end

"""One serialized 512×512 inference session with 256 prompt and two reference slots."""
struct Resident512{A,B,C}
    dev::M.Device
    tokenizer::QwenTokenizer
    weights::A
    inputs::B
    stages::C
    lock::ReentrantLock
end

function Resident512(dev, snapshot=nothing; directory=ASSET_DIR)
    tuning = joinpath(directory,"ada-nf4-tuning.toml")
    isfile(tuning) && BLAS.load_tuning!(tuning)
    tokenizer = load_tokenizer(snapshot)
    encoder = Weights(dev,checkpoint(snapshot, "text_encoder", "model"))
    denoiser = Weights(dev,checkpoint(snapshot, "transformer", "diffusion_pytorch_model"))
    embeddings = weight(encoder,"language_model.embed_tokens.weight")
    ids = M.Buffer(dev,Int32,(APP_PROMPT,))
    text_mask = M.Buffer(dev,Float16,(APP_PROMPT,APP_PROMPT))
    text_rope = ntuple(_ -> M.Buffer(dev,Float16,(64,APP_PROMPT)),2)
    g = M.Graph(dev)
    width = size(embeddings,1)
    embeds = temporary(g,Float16,width,APP_PROMPT)
    M.dispatch!(g,gather_prompt!,(embeds,embeddings,ids,Int32(width),Int32(length(embeds))),
                length(embeds); group=256,name="gather_prompt")
    retained = text_graph!(g,encoder,embeds,text_mask,text_rope)
    text = declare_text_projection!(g,denoiser,retained)
    encode_text = record(g)

    count = M.Buffer(dev,Int32,(2,))
    ref_offset = M.Buffer(dev,Int32,(1,))
    tokens = M.Buffer(dev,Float16,(512,2REF_TOKENS))
    mask = M.Buffer(dev,Float16,(APP_CONTEXT,APP_CONTEXT))
    rope = ntuple(_ -> M.Buffer(dev,Float16,(128,APP_CONTEXT)),2)
    z = M.Buffer(dev,Float32,(128,OUTPUT_TOKENS))
    step = M.Buffer(dev,Int32[1])
    g = M.Graph(dev)
    times,delta = schedule(APP_SIDE,APP_SIDE,12)
    mods,finalmod = declare_modulation!(g,denoiser,times,34)
    M.runonce!(g)
    KI.synchronize(dev)
    ref = (;tokens,mask,counts=count)
    denoise = record(sampler_graph(dev,denoiser,text,mods,finalmod,z,delta,OUTPUT_GRID,OUTPUT_GRID;
                                    rope,step,reference=ref))

    raw_vae = checkpoint(snapshot, "vae", "diffusion_pytorch_model")
    encoder_path = joinpath(directory,"encoder-512.json")
    decoder_path = joinpath(directory,"decoder-512.json")
    enc_meta = JSON3.read(read(encoder_path,String))
    dec_meta = JSON3.read(read(decoder_path,String))
    scale = M.Buffer(dev,Float32.(dec_meta.latent_scale))
    shift = M.Buffer(dev,Float32.(dec_meta.latent_shift))
    vae_encoder = vae_model(dev,raw_vae,encoder_path,enc_meta)
    vae_decoder = vae_model(dev,raw_vae,decoder_path,dec_meta)
    enc_output = only(vae_encoder.graphs["ideogram_encoder"].outputs)
    dec_input = only(vae_decoder.graphs["ideogram_decoder"].inputs)
    decode = DK.recordedplan(vae_decoder,"ideogram_decoder"; before=ctx -> begin
        input = DK.operand(ctx,dec_input)
        M.dispatch!(ctx.g,unpack_output!,(input,z,scale,shift),length(input);
                    group=256,name="unpack_output")
    end)

    # Initialize the optional slots even for a request without references.
    copyto!(M.storage(tokens),zeros(Float16,size(tokens)))
    inputs = (;ids,text_mask,text_rope,count,ref_offset,mask,rope,z,step,tokens,scale,shift)
    weights = (;encoder=encoder.buffers,denoiser=denoiser.buffers,vae_encoder,vae_decoder)
    stages = (;encode_text,denoise,decode,enc_output)
    return Resident512(dev,tokenizer,weights,inputs,stages,ReentrantLock())
end

function upload_prompt!(runner,ids,grids)
    i = runner.inputs
    n = length(ids)
    pad = APP_PROMPT-n
    host_ids = fill(Int32(-1),APP_PROMPT)
    host_ids[pad+1:end] .= ids
    copyto!(M.storage(i.ids),host_ids)
    causal = Float16[pad < k <= q ? 0 : -Inf for k in 1:APP_PROMPT,q in 1:APP_PROMPT]
    copyto!(M.storage(i.text_mask),causal)
    text_positions = reshape(vcat(zeros(Int32,pad),Int32.(0:n-1)),1,:)
    for (buf,table) in zip(i.text_rope,rope_tables(128,5_000_000,text_positions))
        copyto!(M.storage(buf),table)
    end

    positions = zeros(Int32,3,APP_CONTEXT)
    positions[:,1:APP_PROMPT] .= text_positions
    nrefs = 0
    start = n
    for (h,w) in grids
        for r in 0:h-1, c in 0:w-1
            positions[:,APP_PROMPT+nrefs+r*w+c+1] .= (start,start+r,start+c)
        end
        nrefs += h*w
        start += max(h,w)+1
    end
    imgstart = APP_PROMPT+2REF_TOKENS
    for r in 0:OUTPUT_GRID-1, c in 0:OUTPUT_GRID-1
        positions[:,imgstart+r*OUTPUT_GRID+c+1] .= (65536,65536+r,65536+c)
    end
    for (buf,table) in zip(i.rope,rope_tables(256,5_000_000,positions;sections=(24,20,20)))
        copyto!(M.storage(buf),table)
    end
    active = [pad < token <= APP_PROMPT+nrefs || token > imgstart for token in 1:APP_CONTEXT]
    mask = Float16[active[k] == active[q] ? 0 : -Inf for k in 1:APP_CONTEXT,q in 1:APP_CONTEXT]
    copyto!(M.storage(i.mask),mask)
    copyto!(M.storage(i.count),Int32[pad,nrefs])
    return nothing
end

function reference_grid(image)
    h,w = size(image)
    all(s -> REF_MIN_SIDE <= s <= APP_SIDE && s % 32 == 0,(h,w)) || throw(ArgumentError(
        "Reference dimensions must be multiples of 32 between $REF_MIN_SIDE and $APP_SIDE."))
    return h÷32,w÷32
end

function reference_pixels(image)
    return Float16[2f0*Float32((red,green,blue)[c](RGB(image[y,x])))-1f0
                   for x in axes(image,2),y in axes(image,1),c in 1:3,_ in 1:1]
end

function encode_reference!(runner,image,grid,offset)
    i,s = runner.inputs,runner.stages
    h,w = grid
    plan = DK.recordedplan(runner.weights.vae_encoder,"ideogram_encoder"; dims=(;h,w),after=ctx -> begin
        moments = DK.operand(ctx,s.enc_output)
        args = (i.tokens,moments,i.scale,i.shift,i.ref_offset,Int32(w),Int32(h))
        M.dispatch!(ctx.g,pack_reference!,args,512*w*h;group=256,name="pack_reference")
    end)
    copyto!(M.storage(i.ref_offset),Int32[offset])
    DK.replay!(plan,"ideogram_encoder",(reference_pixels(image),))
    return nothing
end

function checked_prompt_ids(runner,prompt,editing)
    isempty(strip(prompt)) && throw(ArgumentError("Write a prompt first."))
    ids = prompt_ids(runner.tokenizer,prompt;editing)
    length(ids) <= APP_PROMPT || throw(ArgumentError(
        "This prompt uses $(length(ids)) tokens including chat formatting. The limit is $APP_PROMPT."))
    return ids
end

function generate(runner::Resident512,prompt,references=(); seed=rand(UInt32), progress=identity)
    length(references) <= 2 || throw(ArgumentError("Choose up to two reference images."))
    ids = checked_prompt_ids(runner,prompt,!isempty(references))
    grids = map(reference_grid,references)
    return lock(runner.lock) do
        i,s,dev = runner.inputs,runner.stages,runner.dev
        progress("Encoding prompt…")
        upload_prompt!(runner,ids,grids)
        M.run!(s.encode_text)
        KI.synchronize(dev)
        offset = 0
        for (index,(image,grid)) in enumerate(zip(references,grids))
            progress("Encoding reference $index of $(length(references))…")
            encode_reference!(runner,image,grid,offset)
            KI.synchronize(dev)
            offset += prod(grid)
        end
        copyto!(M.storage(i.z),randn(MersenneTwister(seed),Float32,128,OUTPUT_TOKENS))
        copyto!(M.storage(i.step),Int32[1])
        for n in 1:12
            progress("Generating · step $n of 12")
            M.run!(s.denoise)
            KI.synchronize(dev)
        end
        progress("Decoding image…")
        M.run!(s.decode.plan)
        return rgb_pixels(Array(only(s.decode.outputs)))
    end
end
