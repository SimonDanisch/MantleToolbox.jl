# Host validation and launch metadata for immutable compiler plans.
function copy_access_metadata(copy)
    domain=map(_layout_size,layout_shape(copy.map.layout))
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
@generated function plan_copy_access_static(::Val{P},runtime,base_alignment,offset,::Type{T}) where {P,T}
    meta=copy_access_metadata(P); R,K=logical_shape(P.map)
    bytes=copy_width(P)*sizeof(T)
    alignment=max(copy_alignment(P),bytes)
    :(begin
        xr,xk=runtime
        narrow=(Int128($(R-1))*xr+Int128($(K-1))*xk)*$(sizeof(T))<=typemax(UInt32)
        wide=$(bytes in (8,16) && meta.direction!==:none) && base_alignment>=$alignment &&
            (offset-1)*$(sizeof(T))%$alignment==0 &&
            $(meta.direction===:r ? :(xr==1) : :(xk==1)) &&
            (Int128($(meta.gr))*xr*$(sizeof(T)))%$alignment==0 &&
            (Int128($(meta.gk))*xk*$(sizeof(T)))%$alignment==0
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
function finish_plan_launch(::Val{P},l,::Val{VA},::Val{VB},::Val{NA},::Val{NB},::Type{AI}) where {P,VA,VB,NA,NB,AI}
    args=Base.setindex(Base.setindex(l.args,Val(VA),8),Val(VB),9)
    mapped_matrix(P) && (args=Base.setindex(args,Val(false),10))
    ArrayLaunch(PlannedGemmKernel{P,NA,NB,AI}(),args,l.ndrange,l.group;workgroup_bound=l.workgroup_bound)
end

function prepare_plan(plan::GemmPlan,C,A,B; splits::Int=1,
                      device=Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])))
    validated_plan(Val(plan))
    cfg=plan_config(plan)
    a=gemmstrides(A); b=gemmstrides(B); c=gemmstrides(C)
    dev=device
    AI=Mantle.address_index_type(dev)
    shared_bytes=params(cfg).ST*sum(plan_storage(plan))*sizeof(stagingtype(cfg))+plan_scratch_bytes(plan)
    I=params(cfg).I
    if mapped_matrix(plan)
        KI.supports_coopmat_mapped(dev,KI.MatrixShape(Float16,Float32,16,16,16,KI.SubgroupScope())) ||
            throw(UnsupportedPlan("device does not implement mapped matrix memory operations"))
    end
    bounded_reference_pipeline(plan) && !KI.supports_compiler_phase_boundary(dev) &&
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
    va,na=plan_copy_access(plan.copy_a,a,(a[3],a[4]),eltype(A))
    vb,nb=plan_copy_access(plan.copy_b,b,(b[4],b[3]),eltype(B))
    prepared_plan(Val(plan),plan_flag(va),plan_flag(vb),plan_flag(na),plan_flag(nb),AI)
end

# Contains only immutable recipe/index/copy proof, never operand buffers or a
# device. Public caches may reuse it only after an exact operation signature hit.
struct PreparedPlan{P,VA,VB,NA,NB,AI} end
prepared_plan(::Val{P},::Val{VA},::Val{VB},::Val{NA},::Val{NB},::Type{AI}) where {P,VA,VB,NA,NB,AI} =
    PreparedPlan{P,VA,VB,NA,NB,AI}()
function launch(::PreparedPlan{P,VA,VB,NA,NB,AI},C,A,B;kwargs...) where {P,VA,VB,NA,NB,AI}
    cfg=plan_config(P)
    shared_bytes=params(cfg).ST*sum(plan_storage(P))*sizeof(stagingtype(cfg))+plan_scratch_bytes(P)
    l=launch_configuration(cfg,C,A,B,Val(mapped_matrix(P)),shared_bytes;kwargs...)
    finish_plan_launch(Val(P),l,Val(VA),Val(VB),Val(NA),Val(NB),AI)
end
function launch(plan::GemmPlan,C,A,B;kwargs...)
    prepared=prepare_plan(plan,C,A,B;splits=get(kwargs,:splits,1))
    launch(prepared,C,A,B;kwargs...)
end
