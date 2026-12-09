# ── matrix-vector products ───────────────────────────────────────────────────

# `y = A x` for a column-major A (rows contiguous) is bandwidth: every element of A is read
# once. A lane owns 16 bytes of consecutive rows (8 fp16 or 4 fp32) and walks its range of
# K, one wide load of A and one element of x per column. K partitions are reduced
# either within the workgroup, or by a second dispatch when more workgroups help.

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
function gemv_body(T,R,KP,U,localreduce)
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
            m0=(rb*Int32($R)+tid)*Int32($V)
            k0=sp*kchunk;k1=min(K,k0+kchunk)
        end)
        $([:($a=(VecElement(0f0),VecElement(0f0),VecElement(0f0),VecElement(0f0))) for a in accs]...)
        if m0+Int32($V)<=M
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
                $([:(@inbounds P[m0+Int32($(4(w-1)+d))+sp*M]=$(accs[w])[$d].value)
                   for w in 1:W for d in 1:4]...)
            elseif m0<M
                $([quote
                    r=m0+Int32($(4(w-1)+d-1))
                    if r<M
                        @inbounds P[r+Int32(1)+sp*M]=$(accs[w])[$d].value
                    end
                end for w in 1:W for d in 1:4]...)
            end
        end)
        nothing
    end
end

# `nrb`: the row blocks a split's workgroups cover, as a divisor (`griddivrem`).
@generated function gemv_kernel!(P,A,x,::Val{WG},M::Int32,K::Int32,ao::Int32,ac::Int32,
        xo::Int32,xs::Int32,kchunk::Int32,nrb::Mantle.FastDiv32) where {WG}
    gemv_body(eltype(A),WG,1,1,false)
end

"A workgroup's row lanes, K lanes, and columns prefetched by each lane."
struct LocalGemv{R,KP,U} end

@generated function gemv_local_kernel!(y,A,x,bias,epi,::LocalGemv{R,KP,U},M::Int32,K::Int32,
        ao::Int32,ac::Int32,xo::Int32,xs::Int32,yo::Int32,ys::Int32,α::Float32,β::Float32) where {R,KP,U}
    gemv_body(eltype(A),R,KP,U,true)
end

"""
    gemv_launches(y, A, x, splits; α, β, bias, epi) -> Vector{KernelLaunch}

`y = epi.(α * A * x + β * y .+ bias)` for a column-major `A` (unit row stride, 16-byte
aligned columns): the split product into fp32 partials it owns (M x 1 x splits,
`Mantle.splitscratch`), then the reduce.
"""
function gemv_launches(y, A, x, splits::Int; α = 1f0, β = 0f0, bias = nothing, epi = identity, wg::Int = 256)
    a = gemmstrides(A); xs = gemmstrides(x)
    M, K = size(A, 1), size(A, 2)
    a[3] == 1 || throw(ArgumentError("gemv: A must have unit row stride"))
    P = Mantle.splitscratch(y, M, 1, splits)
    V = gemv_rows(eltype(A))
    nrb = cld(cld(M, V), wg)
    kchunk = cld(K, splits)
    # x as a vector: element k (0-based) at xs[1][xo + k*stride]
    xo, xstride = xs[2], (size(x, 1) == 1 ? xs[4] : xs[3])
    # The grid's indices, below splits * nrb, divide by nrb exactly up to typemax(Int32); an empty A
    # runs no workgroup.
    Int128(splits) * nrb <= typemax(Int32) || throw(ArgumentError("gemv: $(splits) splits of $(nrb) row blocks exceed typemax(Int32) workgroups"))
    args = (P, a[1], xs[1], Val(wg), Int32(M), Int32(K), Int32(a[2]), Int32(a[4]), Int32(xo), Int32(xstride), Int32(kchunk),
            Mantle.FastDiv32(Int32(max(nrb, 1))))
    return [KernelLaunch(gemv_kernel!, args, splits * nrb * wg, wg), reduce_launch(y, P; α, β, bias, epi)]
end

"""Whether `gemv_launches` can run this product: column-major A whose columns start on
16-byte boundaries."""
function gemvok(A)
    a = gemmstrides(A)
    a === nothing && return false
    V = gemv_rows(eltype(A))
    a[3] == 1 && (a[2] - 1) % V == 0 && a[4] % V == 0 && Mantle.basealignment(a[1]) >= 16
end

function gemv_launches(y,A,x,policy::LocalGemv{R,KP,U};
        α=1f0,β=0f0,bias=nothing,epi=identity) where {R,KP,U}
    a=gemmstrides(A);v=gemmstrides(x);c=gemmstrides(y)
    dev=Mantle.Device(Mantle.KernelAbstractions.get_backend(c[1])); caps=Mantle.caps(dev)
    ispow2(R) && ispow2(KP) && U>=1 && caps.subgroup>=R && caps.subgroup%(R)==0 &&
        R*KP%caps.subgroup==0 && R*KP<=caps.workgrouplimit &&
        4R*KP*gemv_rows(eltype(A))<=caps.sharedbudget && KI.supports_shuffle(dev,Float32) ||
        throw(ArgumentError("unsupported local GEMV reduction policy"))
    gemvok(A) || throw(ArgumentError("local GEMV requires aligned, contiguous rows"))
    M,K=size(A)
    args=(c[1],a[1],v[1],bias,epi,policy,Int32(M),Int32(K),Int32(a[2]),Int32(a[4]),Int32(v[2]),
          Int32(size(x,1)==1 ? v[4] : v[3]),Int32(c[2]),Int32(c[3]),Float32(α),Float32(β))
    wg=R*KP
    [KernelLaunch(gemv_local_kernel!,args,cld(M,R*gemv_rows(eltype(A)))*wg,wg)]
end

function gemvpolicy(dev,M,K,::Type{T}) where {T}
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
