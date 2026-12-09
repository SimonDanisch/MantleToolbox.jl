# Host validation and launch metadata for immutable compiler plans.
function copy_access_metadata(copy)
    domain=map(shape_size,layout_shape(copy.map.layout))
    # Include every tile origin as well as the per-lane offsets. This proves
    # alignment across output tiles and K steps without Config's fixed16 rule.
    gr,gk=logical_shape(copy.map); direction=nothing; contiguous=true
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
# `extent` is the operand's (rows, K): a uniform copy base stays at the tile's K origin, so
# its offsets must cover every K block, not one, and a wide access lies wholly inside or past
# the extent along it (CUTLASS's `GemmUniversal::can_implement` alignment of extents).
@generated function plan_copy_access_static(::Val{P},runtime,base_alignment,offset,extent,::Type{T}) where {P,T}
    meta=copy_access_metadata(P); R,K=logical_shape(P.map)
    width=copy_width(P); bytes=width*sizeof(T)
    alignment=max(copy_alignment(P),bytes)
    :(begin
        xr,xk=runtime
        rows,ks=extent
        wide=$(bytes in (8,16) && meta.direction!==:none) && base_alignment>=$alignment &&
            (offset-1)*$(sizeof(T))%$alignment==0 &&
            $(meta.direction===:r ? :(xr==1) : :(xk==1)) &&
            (Int128($(meta.gr))*xr*$(sizeof(T)))%$alignment==0 &&
            (Int128($(meta.gk))*xk*$(sizeof(T)))%$alignment==0 &&
            $(meta.direction===:r ? :rows : :ks)%$width==0
        wide,wide && uniform_offsets_fit($R,ks,runtime,$(sizeof(T)))
    end)
end
function plan_copy_access(copy,x,runtime,extent,T)
    all(>=(0),runtime) || throw(UnsupportedPlan("negative operand strides have no plan address lowering"))
    plan_copy_access_static(Val(copy),runtime,Mantle.basealignment(x[1]),x[2],extent,T)
end

"Prove full-array address intermediates in element AND byte units on the host."
function plan_address_legal(::Type{AI},dims,offset,strides,element_bytes) where AI<:Integer
    all(>=(0),strides) && offset>=1 || return false
    # Multiply after promotion, not after a potentially overflowing tile index.
    extent=Int128(offset)+sum((Int128(max(d-1,0))*s for (d,s) in zip(dims,strides));init=Int128(0))
    extent<=typemax(AI) && extent*element_bytes<=typemax(AI)
end

"Bound tile rounding and split-range control arithmetic separately from addresses."
function plan_control_legal(cfg,M,N,K,splits)
    splits>=1 || return false
    limit=typemax(params(cfg).I)
    M>=0 && N>=0 && K>=0 || return false
    Int128(M)+bm(cfg)<=limit && Int128(N)+bn(cfg)<=limit && Int128(K)+bk(cfg)<=limit || return false
    ksplit=cld(cld(Int128(K),bk(cfg)),splits)*bk(cfg)
    Int128(splits)*ksplit+bk(cfg)<=limit
end

# Literal branches expose the small set of possible types to inference. Direct
# Val(runtime_bool) / Kernel{runtime_bool} construction otherwise boxes the
# entire launch tuple and performs dynamic type construction on every call.
@inline plan_flag(x::Bool)=x ? Val(true) : Val(false)
launch_value(x)=x
launch_value(::Val{x}) where x=x

"""
    vector_output(plan, output, co, cr, cc, ps) -> Bool

Host proof that a mapped exact plan's epilogue may store its fragment bundles as
vectors ([`Shaders.ProvenVectorBundle`](@ref)) into `output`, the array its launch
writes (C or the split partials), with one-based offset `co`, row and column strides
`cr`, `cc` and split plane stride `ps`. A bundle holds the `STM` fragments of rows
`4c+f` ([`bundled_output_rows`](@ref)), so a unit row stride makes its destinations consecutive, and
its first row, a multiple of `STM`, starts a whole vector when the zero-based offset,
the column stride, the plane stride and the base alignment are multiples of it. The
destinations lie in `output`, so an output of at most 2^32 bytes keeps them within
2^32 bytes of its pointer.
"""
function vector_output(plan,output,co,cr,cc,ps)
    p=params(plan_config(plan));width=p.STM
    mapped_matrix(plan) && p.EXACT && cr==1 && (co-1)%width==0 && cc%width==0 && ps%width==0 &&
        Mantle.basealignment(output)>=width*sizeof(eltype(output)) &&
        Int128(length(output))*sizeof(eltype(output))<=Int128(typemax(UInt32))+1
end

# The bounded offset types of the launch's host proof (`bounded_offsets`).
bounded_offsets(::GemmKernel{C,UA,UB,AI,BO}) where {C,UA,UB,AI,BO} = BO

function finish_plan_launch(::Val{P},l,::Val{VA},::Val{VB},::Val{UA},::Val{UB},::Type{AI}) where {P,VA,VB,UA,UB,AI}
    args=Base.setindex(Base.setindex(l.args,Val(VA),8),Val(VB),9)
    mapped_matrix(P) && (args=Base.setindex(args,Val(false),10))
    shape=args[12]
    co,cr,cc,ps=map(launch_value,(shape[4],shape[5],shape[6],shape[14]))
    BO=bounded_offsets(l.kern)
    kern=vector_output(P,args[1],co,cr,cc,ps) ? PlannedGemmKernel{P,UA,UB,true,AI,BO}() : PlannedGemmKernel{P,UA,UB,false,AI,BO}()
    KernelLaunch(kern,args,l.ndrange,l.group;workgroup_bound=l.workgroup_bound)
end

function prepare_plan(plan::GemmPlan,C,A,B; splits::Int=1,
                      device=Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])))
    validated_plan(Val(plan))
    cfg=plan_config(plan)
    a=gemmstrides(A); b=gemmstrides(B); c=gemmstrides(C)
    dev=device
    AI=address_index_type(dev)
    I=params(cfg).I
    if mapped_matrix(plan)
        Shaders.supports_coopmat_mapped(dev,Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope())) ||
            throw(UnsupportedPlan("device does not implement mapped matrix memory operations"))
    end
    reuses_operand_slot(plan) && !Shaders.supports_compiler_phase_boundary(dev) &&
        throw(UnsupportedPlan("device does not implement the requested operand-phase compiler boundary"))
    all(x->typemin(I)<=x<=typemax(I),(size(A)...,size(B)...,size(C)...,
        a[2:4]...,b[2:4]...,c[2:4]...)) ||
        throw(UnsupportedPlan("shape, stride or offset exceeds the kernel argument index type"))
    plan_address_legal(I,size(C),c[2],(c[3],c[4]),1) &&
        plan_address_legal(AI,size(C),c[2],(c[3],c[4]),sizeof(eltype(C))) ||
        throw(UnsupportedPlan("output span exceeds the existing epilogue index type"))
    splits>=1 || throw(ArgumentError("splits must be positive"))
    traversal_params(plan.traversal).stagger>0 && splits>1 &&
        throw(UnsupportedPlan("K stagger requires an unsplit product; split traversal has no defined contract"))
    plan_control_legal(cfg,size(A,1),size(B,2),size(A,2),splits) ||
        throw(UnsupportedPlan("tile or split control arithmetic exceeds the kernel index type"))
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
    va,ua=plan_copy_access(plan.copy_a,a,(a[3],a[4]),(size(A,1),size(A,2)),eltype(A))
    vb,ub=plan_copy_access(plan.copy_b,b,(b[4],b[3]),(size(B,2),size(A,2)),eltype(B))
    prepared_plan(Val(plan),plan_flag(va),plan_flag(vb),plan_flag(ua),plan_flag(ub),AI)
end

# Contains only immutable recipe/index/copy proof, never operand buffers or a
# device. Public caches may reuse it only after an exact operation signature hit.
# VA/VB: 16-byte copies; UA/UB: UniformBase copy addressing proved for the shape.
struct PreparedPlan{P,VA,VB,UA,UB,AI} end
prepared_plan(::Val{P},::Val{VA},::Val{VB},::Val{UA},::Val{UB},::Type{AI}) where {P,VA,VB,UA,UB,AI} =
    PreparedPlan{P,VA,VB,UA,UB,AI}()
function launch(::PreparedPlan{P,VA,VB,UA,UB,AI},C,A,B;kwargs...) where {P,VA,VB,UA,UB,AI}
    l=launch_configuration(plan_config(P),C,A,B,Val(mapped_matrix(P)),recipe_shared_bytes(P);kwargs...)
    finish_plan_launch(Val(P),l,Val(VA),Val(VB),Val(UA),Val(UB),AI)
end
function launch(plan::GemmPlan,C,A,B;kwargs...)
    prepared=prepare_plan(plan,C,A,B;splits=get(kwargs,:splits,1))
    launch(prepared,C,A,B;kwargs...)
end
