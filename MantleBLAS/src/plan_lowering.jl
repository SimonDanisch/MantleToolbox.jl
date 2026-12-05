"Check every invariant required by the current opaque matrix-load lowering."
function validate_plan(plan::GemmPlan)
    cfg=plan_config(plan); p=params(cfg)
    expected=MatrixPlan(p.AT;replication=(p.STM,p.STN,p.KA))
    typeof(plan.matrix) === typeof(expected) || throw(UnsupportedPlan(
        "matrix orientation/interleaving requires a mapped matrix-load capability; opaque fragment ownership is not inferred"))
    pp=pipeline_params(plan.pipeline)
    pp == (;buffers=p.ST,phases=p.KA,operand_slots=p.KA,prefetch=prefetch_staging(cfg)) ||
        throw(UnsupportedPlan("requested operand-slot lifetime or shared pipeline has no lowering"))
    typeof(plan.traversal) === typeof(TraversalPlan(group=p.G)) ||
        throw(UnsupportedPlan("K stagger traversal has no lowering"))
    for (op,copy) in ((:A,plan.copy_a),(:B,plan.copy_b))
        R=op===:A ? bm(cfg) : bn(cfg); K=bk(cfg); sw=sharedwidth(cfg)
        logical_shape(copy.map)==(R,K) || throw(ArgumentError("copy logical shape differs from matrix tile"))
        domain=map(_layout_size,layout_shape(copy.map.layout))
        domain[1]==wgsize(cfg) && domain[2]==copy_width(copy) && copy_width(copy)%sw==0 ||
            throw(UnsupportedPlan("copy domain must use one workgroup and whole shared vectors"))
        canonical=operand_copy_plan(cfg,op,Float16)
        typeof(copy.source)===typeof(Layout((R,K),(RuntimeStride{1}(),RuntimeStride{2}()))) ||
            throw(UnsupportedPlan("source memory map must preserve the supplied operand strides"))
        validate_copy(copy;runtime_strides=(1,R),source_elements=R*K,
            destination_elements=smem_len(cfg,op)*sw)
        for k in 0:K-1,r in 0:R-1
            copy.destination((r,k))==canonical.destination((r,k)) || throw(UnsupportedPlan(
                "shared memory map needs a matching mapped matrix loader"))
        end
        for rep in 0:domain[3]-1,t in 0:domain[1]-1,v in 0:sw:domain[2]-1
            dst=destination_offset(copy,t,v,rep)
            dst%sw==0 && all(j->destination_offset(copy,t,v+j,rep)==dst+j,0:sw-1) ||
                throw(UnsupportedPlan("copy destination scatters within a shared vector"))
        end
    end
    true
end

# The plan's coordinate map, runtime source layout and static shared layout are
# consumed here. No staging address comes from Config's old thread equations.
function planned_staging(plan, op, cont, mode, Tg, narrow, AI=Int64)
    cfg=plan_config(plan); I=params(cfg).I; sw=sharedwidth(cfg)
    copy=op===:A ? plan.copy_a : plan.copy_b
    cp=QuoteNode(copy); V=copy_width(copy); W=V÷sw
    domain=map(_layout_size,layout_shape(copy.map.layout))
    s,X=op===:A ? (:sA,:A) : (:sB,:B)
    xo,xr,xk,r0,RT=op===:A ? (:ao,:ar,:ac,:tm,:M) : (:bo,:bc,:br,:tn,:N)
    setup=quote end; fetch=quote end; store=quote end
    for rep in 0:domain[3]-1
        lo=Symbol(op,mode,:planlo,rep); vals=Symbol(op,mode,:planvalues,rep)
        # Host proof established the byte range; truncation carries that proof
        # without introducing a redundant device-side conversion exception.
        push!(setup.args,:($lo = $(narrow ? :((source_offset($cp,tid,$I(0),$I($rep),($AI($xr),$AI($xk)))*$AI($(sizeof(Tg)))) % UInt32) : :(source_offset($cp,tid,$I(0),$I($rep),($AI($xr),$AI($xk)))*$AI($(sizeof(Tg)))))))
        if mode===:vec
            loader=prefetch_staging(cfg) ? :readonly16 : :load16
            push!(fetch.args,:($vals=stagevectors($cfg,$Tg,$loader(pointer($X,$AI($xo)+$AI($r0)*$AI($xr)+$AI(kf)*$AI($xk))+$lo))))
        end
        for w in 0:W-1
            si=Symbol(op,mode,:plansi,rep,:_,w); v=Symbol(op,mode,:planv,rep,:_,w)
            push!(setup.args,:($si=$I(1)+destination_offset($cp,tid,$I($(w*sw)),$I($rep))÷$I($sw)))
            if mode===:vec
                push!(fetch.args,:($v=$vals[$(w+1)]))
            else
                elements=Any[]
                for j in 0:sw-1
                    value=w*sw+j
                    coords=:(($cp).map(tid,$I($value),$I($rep)))
                    src=:(source_offset($cp,tid,$I($value),$I($rep),($AI($xr),$AI($xk))))
                    index=:($AI($xo)+$AI($r0)*$AI($xr)+$AI(kf)*$AI($xk)+$src)
                    x=:(@inbounds $(stagingtype(cfg))($X[$index]))
                    mode===:guarded && (x=:(($r0+$coords[1]<$RT && kf+$coords[2]<K) ? $x : zero($(stagingtype(cfg)))))
                    push!(elements,x)
                end
                packed=sw==8 ? Expr(:tuple,[:(packhalves($(elements[j]),$(elements[j+1]))) for j in 1:2:8]...) :
                    Expr(:tuple,[:(VecElement($x)) for x in elements]...)
                push!(fetch.args,:($v=$packed))
            end
            push!(store.args,:(@inbounds $s[$si+off]=$v))
        end
    end
    setup,fetch,store
end

struct PlannedGemmKernel{Plan,NarrowA,NarrowB,AddressIndex} <: Function end
@generated function (::PlannedGemmKernel{P,NA,NB,AI})(C,A,B,bias,epi,::Val{LA},::Val{LB},::Val{VA},::Val{VB},::Val{SO},::Val{SPLIT},
        M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps,α,β) where {P,NA,NB,AI,LA,LB,VA,VB,SO,SPLIT}
    cfg=plan_config(P); I=params(cfg).I
    names=(:M,:N,:K,:co,:cr,:cc,:ao,:ar,:ac,:bo,:br,:bc,:ksplit,:ps)
    types=(M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps)
    statics=[:($n=$(I(t.parameters[1]))) for (n,t) in zip(names,types) if t<:Val]
    body=gemm_body(cfg,LA,LB,VA,VB,SO,eltype(A),eltype(B),SPLIT;
        staging_emitter=(c,op,cont,mode,T)->planned_staging(P,op,cont,mode,T,op===:A ? NA : NB,AI))
    quote
        $(statics...)
        $body
    end
end

@generated function validated_plan(::Val{P}) where P
    validate_plan(P)
    :(true)
end

function copy_access_metadata(copy)
    domain=map(_layout_size,layout_shape(copy.map.layout))
    gr=gk=0; direction=nothing; contiguous=true
    for rep in 0:domain[3]-1,t in 0:domain[1]-1
        r,k=copy.map(t,0,rep); gr=gcd(gr,r); gk=gcd(gk,k)
        for v in 1:domain[2]-1
            rv,kv=copy.map(t,v,rep)
            delta=(rv-r,kv-k)
            thisdir=delta==(v,0) ? :r : delta==(0,v) ? :k : :none
            direction===nothing && (direction=thisdir)
            contiguous &= thisdir===direction && thisdir!==:none
        end
    end
    (;gr,gk,direction=contiguous ? direction : :none)
end
@generated function plan_copy_access_static(::Val{P},runtime,base_alignment,offset,::Type{T}) where {P,T}
    meta=copy_access_metadata(P); R,K=logical_shape(P.map)
    :(begin
        xr,xk=runtime
        narrow=(Int128($(R-1))*xr+Int128($(K-1))*xk)*$(sizeof(T))<=typemax(UInt32)
        wide=$(copy_width(P)*sizeof(T)==16 && meta.direction!==:none) && base_alignment>=16 &&
            (offset-1)*$(sizeof(T))%16==0 &&
            $(meta.direction===:r ? :(xr==1) : :(xk==1)) &&
            (Int128($(meta.gr))*xr*$(sizeof(T)))%16==0 &&
            (Int128($(meta.gk))*xk*$(sizeof(T)))%16==0
        wide,narrow
    end)
end
function plan_copy_access(copy,x,runtime,T)
    all(>=(0),runtime) || throw(UnsupportedPlan("negative operand strides have no plan address lowering"))
    plan_copy_access_static(Val(copy),runtime,Mantle.basealignment(x[1]),x[2],T)
end

"Prove full-array address intermediates in element AND byte units on the host."
function plan_address_legal(::Type{AI},dims,offset,strides,element_bytes) where AI<:Integer
    all(>=(0),strides) && offset>=1 || return false
    # Multiply after promotion, not after a potentially overflowing tile index.
    extent=Int128(offset)+sum((Int128(max(d-1,0))*s for (d,s) in zip(dims,strides));init=Int128(0))
    extent<=typemax(AI) && extent*element_bytes<=typemax(AI)
end

function launch(plan::GemmPlan,C,A,B;kwargs...)
    validated_plan(Val(plan))
    cfg=plan_config(plan)
    a=gemmstrides(A); b=gemmstrides(B); c=gemmstrides(C)
    dev=Mantle.Device(Mantle.KernelAbstractions.get_backend(a[1]))
    AI=Mantle.address_index_type(dev)
    I=params(cfg).I
    all(x->typemin(I)<=x<=typemax(I),(size(A)...,size(B)...,size(C)...,
        a[2:4]...,b[2:4]...,c[2:4]...)) ||
        throw(UnsupportedPlan("shape, stride or offset exceeds the kernel argument index type"))
    plan_address_legal(I,size(C),c[2],(c[3],c[4]),1) &&
        plan_address_legal(AI,size(C),c[2],(c[3],c[4]),sizeof(eltype(C))) ||
        throw(UnsupportedPlan("output span exceeds the existing epilogue index type"))
    splits=get(kwargs,:splits,1)
    if splits>1
        partial_elements=Int128(size(C,1))*size(C,2)*splits
        partial_elements<=typemax(I) && partial_elements*sizeof(Float32)<=typemax(AI) ||
            throw(UnsupportedPlan("split partial planes exceed the existing epilogue index type"))
    end
    plan_address_legal(AI,size(A),a[2],(a[3],a[4]),sizeof(eltype(A))) &&
        plan_address_legal(AI,size(B),b[2],(b[3],b[4]),sizeof(eltype(B))) &&
        plan_address_legal(AI,logical_shape(plan.copy_a.map),1,(a[3],a[4]),sizeof(eltype(A))) &&
        plan_address_legal(AI,logical_shape(plan.copy_b.map),1,(b[4],b[3]),sizeof(eltype(B))) ||
        throw(UnsupportedPlan("operand span exceeds backend address arithmetic or uses negative strides"))
    l=launch(cfg,C,A,B;kwargs...)
    va,na=plan_copy_access(plan.copy_a,a,(a[3],a[4]),eltype(A))
    vb,nb=plan_copy_access(plan.copy_b,b,(b[4],b[3]),eltype(B))
    # Tile origins and K increments must retain the alignment proven above.
    va &= wideok(a,vecdim(cfg,Val(:A))===:r ? (a[3],a[4]) : (a[4],a[3]))
    vb &= wideok(b,vecdim(cfg,Val(:B))===:r ? (b[4],b[3]) : (b[3],b[4]))
    args=Base.setindex(Base.setindex(l.args,Val(va),8),Val(vb),9)
    ArrayLaunch(PlannedGemmKernel{plan,na,nb,AI}(),args,l.ndrange,l.group;workgroup_bound=l.workgroup_bound)
end
