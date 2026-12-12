# ── matrix-vector products ───────────────────────────────────────────────────

# A lane owns 16 bytes of consecutive rows (8 fp16 or 4 fp32) and walks its part of K.
# Copies use scalar loads for unaligned columns. Single-vector products may reduce K
# within one workgroup. Batched products distribute vectors across workgroups and share
# the same split-K partials and epilogue as the single-vector path.

"""Rows a lane owns: one 16-byte load of A's elements."""
gemv_rows(::Type{T}) where {T} = 16 ÷ sizeof(T)

"""The rows' four-element vectors of one 16-byte load, as Float32."""
@inline gemv_lanes(::Type{Float32}, v::U4) = vectors(Float32, v)
@inline gemv_lanes(::Type{Float16}, v::U4) = (h = vectors(Float16, v); (tosmem(Float32, h[1]), tosmem(Float32, h[2])))

# Both reduction policies share the vector loads, accumulation and tail handling.
# The local policy first reduces within subgroups, then combines their partials
# in shared memory and applies the epilogue in the same dispatch.
function gemv_prefetch_expr(T,W,accs,U,readonly)
    fetch=quote end;calc=quote end
    loader=readonly ? :readonly16 : :load16
    for u in 0:U-1
        v=Symbol(:vbulk,u);xk=Symbol(:xbulk,u)
        push!(fetch.args,quote
            @inbounds $xk=Float32(x[xo+(k+Int32($u))*xs])
            $v=gemv_lanes($T,$loader(pa+Int32($u)*ac*Int32($(sizeof(T)))))
        end)
        for w in 1:W
            value=Expr(:tuple,[:(VecElement(muladd($v[$w][$d].value,$xk,$(accs[w])[$d].value))) for d in 1:4]...)
            push!(calc.args,:($(accs[w])=$value))
        end
    end
    quote
        while k+Int32($U)<=k1
            $fetch
            $calc
            pa+=Int32($U)*ac*Int32($(sizeof(T)))
            k+=Int32($U)
        end
    end
end
function gemv_shuffle_expr(accs,R,KP,W)
    quote
        # A subgroup's size is a power of two (Vulkan, CUDA, ROCm and Metal alike): lanes
        # divide by it with a shift, which has no zero divisor check to throw.
        sg=KI.get_sub_group_size()%Int32;sgshift=trailing_zeros(sg)%Int32
        offset=Int32($R)
        while offset<sg
            $([:($(accs[w])=$(Expr(:tuple,[:(VecElement($(accs[w])[$d].value+KI.shfl_down($(accs[w])[$d].value,offset))) for d in 1:4]...))) for w in 1:W]...)
            offset*=Int32(2)
        end
        if tid&(sg-Int32(1))<Int32($R)
            $([:(@inbounds s[(tid>>sgshift)*Int32($R)+rowlane+Int32($(1+(w-1)*R*KP))]=$(accs[w])) for w in 1:W]...)
        end
    end
end
function gemv_body(T,R,KP,U,localreduce,wide; batched = false)
    V=gemv_rows(T);W=V÷4
    accs=[Symbol(:acc,w) for w in 1:W]
    updates=[:($(accs[w])=$(Expr(:tuple,[:(VecElement(muladd(parts[$w][$d].value,xk,$(accs[w])[$d].value))) for d in 1:4]...))) for w in 1:W]
    quote
        tid=(KI.get_local_id().x-1)%Int32
        $(localreduce ? quote
            rowlane=tid%Int32($R);ks=tid÷Int32($R)
            block=(KI.get_group_id().x-1)%Int32
            m0=(block*Int32($R)+rowlane)*Int32($V)
            chunk=(K+Int32($(KP-1)))÷Int32($KP)
            k0=ks*chunk;k1=min(K,k0+chunk)
            s=KI.localmemory(V4f,Val(($(R*KP*W),)))
        end : quote
            sp,rb=griddivrem((KI.get_group_id().x-1)%Int32,nrb)
            $(batched ? quote
                ncols,xc = batch
                sp,col = griddivrem(sp,ncols)
                xo += col * xc
                plane = sp * (ncols.d % Int32) + col
            end : :(plane = sp))
            m0=(rb*Int32($R)+tid)*Int32($V)
            k0=sp*kchunk;k1=min(K,k0+kchunk)
        end)
        $([:($a=(VecElement(0f0),VecElement(0f0),VecElement(0f0),VecElement(0f0))) for a in accs]...)
        if $wide && m0+Int32($V)<=M
            pa=pointer(A,ao+m0+k0*ac)
            k=k0
            $(U>1 ? gemv_prefetch_expr(T,W,accs,U,true) : nothing)
            while k<k1
                @inbounds xk=Float32(x[xo+k*xs])
                parts=gemv_lanes($T,load16(pa))
                $(updates...)
                pa+=ac*Int32($(sizeof(T)))
                k+=Int32(1)
            end
        elseif m0<M
            k=k0
            while k<k1
                @inbounds xk=Float32(x[xo+k*xs])
                parts=($( [Expr(:tuple,[:(VecElement(m0+Int32($(4(w-1)+d-1))<M ? Float32(@inbounds A[ao+m0+Int32($(4(w-1)+d-1))+k*ac]) : 0f0)) for d in 1:4]...) for w in 1:W]...),)
                $(updates...)
                k+=Int32(1)
            end
        end
        $(localreduce ? quote
        $(gemv_shuffle_expr(accs,R,KP,W))
        KI.barrier(KI.LOCAL_MEM_FENCE)
        if tid<Int32($R)
            for q in Int32(1):((Int32($(R*KP))>>sgshift)-Int32(1))
                $([quote
                    @inbounds v=s[tid+q*Int32($R)+Int32($(1+(w-1)*R*KP))]
                    $(accs[w])=$(Expr(:tuple,[:(VecElement($(accs[w])[$d].value+v[$d].value)) for d in 1:4]...))
                end for w in 1:W]...)
            end
            $([quote
                r=m0+Int32($(4(w-1)+d-1))
                if r<M
                    ci=yo+r*ys
                    @inbounds y[ci]=outval(y,ci,$(accs[w])[$d].value,α,β,bias,r,epi)
                end
            end for w in 1:W for d in 1:4]...)
        end
        end : quote
            if m0+Int32($V)<=M
                $([:(@inbounds P[m0+Int32($(4(w-1)+d))+plane*M]=$(accs[w])[$d].value)
                   for w in 1:W for d in 1:4]...)
            elseif m0<M
                $([quote
                    r=m0+Int32($(4(w-1)+d-1))
                    if r<M
                        @inbounds P[r+Int32(1)+plane*M]=$(accs[w])[$d].value
                    end
                end for w in 1:W for d in 1:4]...)
            end
        end)
        nothing
    end
end

# `nrb`: the row blocks a split's workgroups cover, as a divisor (`griddivrem`).
@generated function gemv_kernel!(P,A,x,::Val{WG},M::Int32,K::Int32,ao::Int32,ac::Int32,
        xo::Int32,xs::Int32,kchunk::Int32,nrb::Mantle.FastDiv32,::Val{Wide}=Val(true),
        batch::Batch=nothing) where {WG,Wide,Batch}
    gemv_body(eltype(A),WG,1,1,false,Wide; batched = Batch !== Nothing)
end

"A workgroup's row lanes, K lanes, and columns prefetched by each lane."
struct LocalGemv{R,KP,U} end

@generated function gemv_local_kernel!(y,A,x,bias,epi,::LocalGemv{R,KP,U},M::Int32,K::Int32,
        ao::Int32,ac::Int32,xo::Int32,xs::Int32,yo::Int32,ys::Int32,α::Float32,β) where {R,KP,U}
    gemv_body(eltype(A),R,KP,U,true,true)
end

"""
    gemv_launches(y, A, x, splits; α, β, bias, epi) -> Vector{KernelLaunch}

`y = epi.(α * A * x + β * y .+ bias)` for a column-major `A` with unit row stride.
Each column of `x` gets its own split product. Reduce the fp32 partials
(`M × N × splits`) and apply the epilogue.
"""
function gemv_launches(y, A, x, splits::Int; α = 1f0, β = 0f0, bias = nothing, epi = identity,
                       wg::Int = 256, partials = nothing)
    a = gemmstrides(A); xs = gemmstrides(x)
    M, K = size(A, 1), size(A, 2)
    N = size(y, 2)
    a[3] == 1 || throw(ArgumentError("gemv: A must have unit row stride"))
    P = partials === nothing ? Mantle.splitscratch(y, M, N, splits) : partials
    V = gemv_rows(eltype(A))
    nrb = cld(cld(M, V), wg)
    kchunk = cld(K, splits)
    # x as a vector: element k (0-based) at xs[1][xo + k*stride]
    xo, xstride = xs[2], (N == 1 && size(x, 1) == 1 ? xs[4] : xs[3])
    groups = Int128(splits) * nrb * N
    groups <= typemax(Int32) || throw(ArgumentError("gemv: $groups workgroups exceed typemax(Int32)"))
    batch = N == 1 ? nothing : (Mantle.FastDiv32(Int32(N)), Int32(xs[4]))
    args = (P, a[1], xs[1], Val(wg), Int32(M), Int32(K), Int32(a[2]), Int32(a[4]), Int32(xo), Int32(xstride), Int32(kchunk),
            Mantle.FastDiv32(Int32(max(nrb, 1))), Val(gemvwide(A, a)), batch)
    return [KernelLaunch(gemv_kernel!, args, Int(groups) * wg, wg), reduce_launch(gemmstrides(y), P; α, β, bias, epi)]
end

"""Declare several matrix-vector products over the same row-contiguous weight."""
function gemv_batch_dispatch!(graph, out, weight, x; name)
    m, n, k = checkdims(out, weight, x)
    (m == 0 || n == 0) && return out
    splits = gemvsplits(Mantle.caps(graph.dev), m * n, k, eltype(weight))
    partials = Mantle.Transient.Buffer(graph, Float32, (m, n, splits))
    Mantle.dispatchlaunches!(graph, gemv_launches(out, weight, x, splits; partials); name)
    return out
end

@inline gemv_weight(w::UInt16) = reinterpret(Float32, UInt32(w) << 16)
@inline gemv_weight(w::Real) = Float32(w)

@inline reduction_chunk(a, i, ::Type{Float32}) = only(vectors(Float32, load16(pointer(a, i))))
@inline reduction_chunk(a, i, ::Type{Float16}) = plan_load8(pointer(a, i))
@inline function reduction_chunk(a, i, ::Type{UInt16})
    halves = plan_load8(pointer(a, i))
    return ntuple(j -> VecElement(reinterpret(UInt16, halves[j].value)), Val(4))
end

# CUTLASS's row-major GEMV maps consecutive reduction elements to lanes.
# Both the strided batch and grouped products use these same per-lane copies.
@inline @generated function kmajor_gemv_partial(weight, x, wi, xi, K, lane,
                                                ::Val{L}, ::Val{V}) where {L,V}
    wt, xt = eltype(weight), eltype(x)
    quote
        acc = 0f0
        stop = $(V == 1 ? :(Int32(0)) : :(K ÷ Int32($(L * V)) * Int32($(L * V))))
        $(V == 1 ? nothing : quote
            k = lane * Int32($V)
            while k < stop
                a = reduction_chunk(weight, wi + k, $wt)
                b = reduction_chunk(x, xi + k, $xt)
                Base.Cartesian.@nexprs $V j -> begin
                    acc = muladd(gemv_weight(a[j].value), Float32(b[j].value), acc)
                end
                k += Int32($(L * V))
            end
        end)
        k = stop + lane
        @inbounds while k < K
            acc = muladd(gemv_weight(weight[wi + k]), Float32(x[xi + k]), acc)
            k += Int32($L)
        end
        return acc
    end
end

@inline @generated function gemv_subgroup_sum(acc, ::Val{L}) where {L}
    quote
        $([:(acc += KI.shfl_xor(acc, Int32($offset))) for offset in ((L >> s) for s in 1:trailing_zeros(L))]...)
        return acc
    end
end

function kmajor_gemv_kernel!(out, weight, x, K::Int32, M::Int32,
                            rows::Mantle.FastDiv32, lanes::Val{L}, ::Val{R}, width::Val) where {L,R}
    col, block = griddivrem((KI.get_group_id().x - 1) % Int32, rows)
    row = block * Int32(R) + (KI.get_sub_group_id() - 1) % Int32
    lane = (KI.get_sub_group_local_id() - 1) % Int32
    if row < M
        wi, xi = row * K + Int32(1), col * K + Int32(1)
        acc = kmajor_gemv_partial(weight, x, wi, xi, K, lane, lanes, width)
        value = gemv_subgroup_sum(acc, lanes)
        lane == 0 && (@inbounds out[col * M + row + Int32(1)] = eltype(out)(value))
    end
    return nothing
end

@inline function kmajor_group_sum(acc, lane, ::Val{G}, subgroup::Val{L}) where {G,L}
    value = gemv_subgroup_sum(acc, subgroup)
    if G != L
        partials = KI.localmemory(Float32, Val((G ÷ L,)))
        if KI.get_sub_group_local_id() == 1
            @inbounds partials[KI.get_sub_group_id()] = value
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
        if lane == 0
            value = 0f0
            @inbounds for i in Int32(1):Int32(G ÷ L)
                value += partials[i]
            end
        end
    end
    return value
end

@inline function kmajor_group_sum(acc, lane, ::Val{L}, ::Val{0}) where {L}
    L == 1 && return acc
    partials = KI.localmemory(Float32, Val((L,)))
    @inbounds partials[lane + Int32(1)] = acc
    offset = Int32(L ÷ 2)
    while offset > 0
        KI.barrier(KI.LOCAL_MEM_FENCE)
        if lane < offset
            acc += @inbounds partials[lane + offset + Int32(1)]
            @inbounds partials[lane + Int32(1)] = acc
        end
        offset ÷= Int32(2)
    end
    return acc
end

# Assign a contiguous interval of workgroups to each problem, as in CUTLASS
# grouped products. Each group reduces exactly one output row.
function kmajor_grouped_kernel!(out1, out2, weight1, weight2, x, K::Int32, M1::Int32,
                                group::Val, width1::Val, width2::Val, subgroup::Val)
    row = (KI.get_group_id().x - 1) % Int32
    lane = (KI.get_local_id().x - 1) % Int32
    second = row >= M1
    wi = (second ? row - M1 : row) * K + Int32(1)
    acc = second ? kmajor_gemv_partial(weight2, x, wi, Int32(1), K, lane, group, width2) :
                   kmajor_gemv_partial(weight1, x, wi, Int32(1), K, lane, group, width1)
    value = kmajor_group_sum(acc, lane, group, subgroup)
    if lane == 0
        if second
            @inbounds out2[row - M1 + Int32(1)] = eltype(out2)(value)
        else
            @inbounds out1[row + Int32(1)] = eltype(out1)(value)
        end
    end
    return nothing
end

function kmajor_gemv_width(weight, x, k)
    wide = eltype(weight) in (UInt16, Float16, Float32) && eltype(x) in (Float16, Float32) &&
           k % 4 == 0 && Mantle.basealignment(weight) >= 16 && Mantle.basealignment(x) >= 16
    return Val(wide ? 4 : 1)
end

"""Declare a row-major weight product using subgroup reductions over K."""
function kmajor_gemv_dispatch!(g, out, weight, x; name)
    K, M = size(weight)
    N = size(x, 2)
    (size(x, 1), size(out)...) == (K, M, N) || throw(DimensionMismatch("K-major GEMV dimensions"))
    (M == 0 || N == 0) && return out
    caps = Mantle.caps(g.dev)
    lanes = caps.subgroup
    ispow2(lanes) && lanes <= caps.workgrouplimit && KI.supports_shuffle(g.dev, Float32) || return nothing
    group = max(lanes, fld(min(128, caps.workgrouplimit), lanes) * lanes)
    rowgroups = group ÷ lanes
    rows = cld(M, rowgroups)
    max(Int128(K) * M, Int128(K) * N, Int128(M) * N,
        Int128(rows) * N) <= typemax(Int32) || return nothing
    args = (out, weight, x, Int32(K), Int32(M), Mantle.FastDiv32(Int32(rows)), Val(lanes),
            Val(rowgroups), kmajor_gemv_width(weight, x, K))
    Mantle.dispatchlaunches!(g, (KernelLaunch(kmajor_gemv_kernel!, args, rows * N * group, group),); name)
    return out
end

"""Declare two row-major matrix-vector products with a shared input in one dispatch."""
function kmajor_gemv_pair_dispatch!(g, out1, out2, weight1, weight2, x; name)
    k, m1, m2 = length(x), length(out1), length(out2)
    (length(weight1), length(weight2)) == (k * m1, k * m2) ||
        throw(DimensionMismatch("K-major GEMV dimensions"))
    rows = m1 + m2
    rows == 0 && return nothing
    max(Int128(k) * m1, Int128(k) * m2, k, rows) <= typemax(Int32) ||
        throw(ArgumentError("K-major GEMV dimensions exceed Int32"))
    caps = Mantle.caps(g.dev)
    lanes = caps.subgroup
    sharedlanes = max(1, caps.sharedbudget ÷ sizeof(Float32))
    group = prevpow(2, min(256, caps.workgrouplimit, sharedlanes))
    shuffle = ispow2(lanes) && lanes <= group && KI.supports_shuffle(g.dev, Float32)
    args = (out1, out2, weight1, weight2, x, Int32(k), Int32(m1), Val(group),
            kmajor_gemv_width(weight1, x, k), kmajor_gemv_width(weight2, x, k), Val(shuffle ? lanes : 0))
    Mantle.dispatchlaunches!(g, (KernelLaunch(kmajor_grouped_kernel!, args, rows * group, group),); name)
    return nothing
end

"""Whether the default GEMM selector can choose vectorized GEMV for this weight."""
function gemvok(A)
    eltype(A) in (Float16, Float32) || return false
    a = gemmstrides(A)
    return a !== nothing && a[3] == 1 && gemvwide(A, a)
end

"""A lane may use a 16-byte load where every column has that alignment."""
function gemvwide(A, a)
    V = gemv_rows(eltype(A))
    return (a[2] - 1) % V == 0 && a[4] % V == 0 && Mantle.basealignment(a[1]) >= 16
end

function gemv_launches(y,A,x,policy::LocalGemv{R,KP,U};
        α=1f0,β=0f0,bias=nothing,epi=identity,
        device=Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(y)[1]))) where {R,KP,U}
    a=gemmstrides(A);v=gemmstrides(x);c=gemmstrides(y)
    caps=Mantle.caps(device)
    ispow2(R) && ispow2(KP) && U>=1 && caps.subgroup>=R && caps.subgroup%(R)==0 &&
        R*KP%caps.subgroup==0 && R*KP<=caps.workgrouplimit &&
        4R*KP*gemv_rows(eltype(A))<=caps.sharedbudget && KI.supports_shuffle(device,Float32) ||
        throw(ArgumentError("unsupported local GEMV reduction policy"))
    gemvok(A) || throw(ArgumentError("local GEMV requires aligned, contiguous rows"))
    M,K=size(A)
    args=(c[1],a[1],v[1],bias,epi,policy,Int32(M),Int32(K),Int32(a[2]),Int32(a[4]),Int32(v[2]),
          Int32(size(x,1)==1 ? v[4] : v[3]),Int32(c[2]),Int32(c[3]),Float32(α),epilogue_beta(Float32(β)))
    wg=R*KP
    [KernelLaunch(gemv_local_kernel!,args,cld(M,R*gemv_rows(eltype(A)))*wg,wg)]
end

function gemvpolicy(dev,M,K,::Type{T}) where {T}
    measured = tuned_local_gemv(dev, M, K, T)
    measured === nothing || return measured
    caps=Mantle.caps(dev)
    # The measured wave64 improvement covers cache-resident matrix-vector
    # products. Larger inputs retain the global split, which streams them faster.
    if T in (Float16,Float32) && caps.subgroup>=64 && caps.cores>0 &&
       M>=2048 && K>=1024 && M*K*sizeof(T)<=64*1024^2 &&
       caps.workgrouplimit>=256 && caps.sharedbudget>=4*256*gemv_rows(T) &&
       KI.supports_shuffle(dev,Float32)
        return LocalGemv{8,32,8}()
    end
    gemvsplits(caps,M,K,T)
end
