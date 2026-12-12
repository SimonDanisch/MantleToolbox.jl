# Host validation and launch metadata for immutable compiler plans.
function copy_access_metadata(copy)
    domain=map(shape_size,layout_shape(copy.map.layout))
    # Include every tile origin as well as the per-lane offsets. This proves
    # alignment across output tiles and K steps.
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
function plan_control_legal(tile,M,N,K,splits)
    splits>=1 || return false
    limit=typemax(params(tile).I)
    M>=0 && N>=0 && K>=0 || return false
    Int128(M)+bm(tile)<=limit && Int128(N)+bn(tile)<=limit && Int128(K)+bk(tile)<=limit || return false
    ksplit=cld(cld(Int128(K),bk(tile)),splits)*bk(tile)
    Int128(splits)*ksplit+bk(tile)<=limit
end

# Literal branches expose the small set of possible types to inference. Direct
# Val(runtime_bool) / Kernel{runtime_bool} construction otherwise boxes the
# entire launch tuple and performs dynamic type construction on every call.
@inline plan_flag(x::Bool)=x ? Val(true) : Val(false)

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
    p=params(plan_tile(plan));width=p.STM
    mapped_matrix(plan) && p.EXACT && cr==1 && (co-1)%width==0 && cc%width==0 && ps%width==0 &&
        Mantle.basealignment(output)>=width*sizeof(eltype(output)) &&
        Int128(length(output))*sizeof(eltype(output))<=Int128(typemax(UInt32))+1
end

"Shared bytes a plan's workgroup takes: every buffer of both operands and the epilogue's scratch."
shared_bytes(plan::GemmPlan)=shared_elements(plan_placement(plan),plan_buffers(plan))*sizeof(stagingtype(plan_tile(plan)))+
    plan_scratch_bytes(plan)

function staged_matrix_facts(dev, facts = Mantle.caps(dev))
    width = Mantle.staged_matrix_gemm_width(dev)
    width > 0 || return nothing
    return Mantle.DeviceCaps(facts; coopmat = true, coopmatsubgroup = width,
                             workgrouplimit = Mantle.staged_matrix_gemm_limit(dev), mapped_matrix = false)
end

function plan_facts(dev, plan)
    facts = Mantle.caps(dev)
    return shared_matrix_operands(plan) ? something(staged_matrix_facts(dev, facts), facts) : facts
end

"""
    launch_refusal(plan, M, N, K, c, β, splits, facts) -> Union{Nothing,String}

Why `plan` cannot compute this product on a device with `facts`, or `nothing`: an exact
tile that does not divide it, an opaque fragment's direct store into an output it cannot
write (β, unaligned columns) unsplit, a workgroup past the device's limits, a split of a
multi-buffered or staggered pipeline, mapped operands on a device without them.
"""
function launch_refusal(plan,M,N,K,c,β,splits,facts)
    tile=plan_tile(plan); p=params(tile)
    splits>=1 || return "splits must be positive"
    p.EXACT && !(M%bm(tile)==0 && N%bn(tile)==0 && K%bk(tile)==0) &&
        return "$(M)x$(N)x$(K) does not tile exactly by $(bm(tile))x$(bn(tile))x$(bk(tile))"
    if !mapped_matrix(plan) && !shared_matrix_operands(plan) && p.AT<:Cooperative && p.EXACT && splits==1
        iszero(β) || return "an exact cooperative-matrix plan does not read C (β = $β)"
        wideok(c,(c[3],c[4])) || return "an exact cooperative-matrix plan requires unit row stride and 16-byte aligned columns in C"
    end
    p.AT<:Cooperative && !Mantle.supports(facts,Mantle.MatrixShape(Float16,Float32,atom_m(p.AT),atom_n(p.AT),atom_k(p.AT),
        Mantle.SubgroupScope())) && return "the device has no $(p.AT) matrix instruction"
    shared_bytes(plan)<=facts.sharedbudget && wgsize(tile)<=facts.workgrouplimit ||
        return "the plan exceeds the device's shared-memory or workgroup limit"
    splits>1 && (plan_buffers(plan)!=1 || traversal_params(plan.traversal).stagger>0) &&
        return "split K runs single-buffered, unstaggered plans"
    mapped_matrix(plan) && !facts.mapped_matrix && return "device does not implement mapped matrix memory operations"
    nothing
end

"""
    plan_refusal(plan, C, A, B, splits, facts, β) -> Union{Nothing,String}

Why `plan` cannot run this operation, or `nothing`: [`launch_refusal`](@ref), and index,
address and split arithmetic the kernel's index and address types do not hold.
"""
function plan_refusal(plan::GemmPlan,C,A,B,splits,facts,β)
    a=gemmstrides(A); b=gemmstrides(B); c=gemmstrides(C)
    reason=operand_refusal(plan,c,a,b,checkdims(C,A,B),splits,facts,β)
    reason===nothing || return reason
    AI=facts.address_index
    plan_address_legal(AI,size(A),a[2],(a[3],a[4]),sizeof(eltype(A))) &&
        plan_address_legal(AI,logical_shape(plan.copy_a.map),1,(a[3],a[4]),sizeof(eltype(A))) ||
        return "operand span exceeds backend address arithmetic"
    nothing
end

"""
    operand_refusal(plan, c, a, b, (M, N, K), splits, facts, β) -> Union{Nothing,String}

[`plan_refusal`](@ref) of operands given as `gemmstrides` tuples, A's address arithmetic
aside, which its source decides: [`launch_refusal`](@ref), and index, address and split
arithmetic the kernel's index and address types do not hold for C and B.
"""
function operand_refusal(plan::GemmPlan,c,a,b,(M,N,K),splits,facts,β)
    validated_plan(Val(plan))
    tile=plan_tile(plan)
    reason=launch_refusal(plan,M,N,K,c,β,splits,facts)
    reason===nothing || return reason
    AI=facts.address_index; I=params(tile).I
    Ta,Tb,Tc=operand_element_type(plan.copy_a.source,a[1]),eltype(b[1]),eltype(c[1])
    atomof(tile)<:Cooperative && !(Ta===Tb===Float16) && return "a matrix atom multiplies half inputs"
    Tc in (Float16,Float32) || !mapped_matrix(plan) || return "mapped matrix output must be Float16 or Float32"
    all(x->typemin(I)<=x<=typemax(I),(M,N,K,a[2:4]...,b[2:4]...,c[2:4]...)) ||
        return "shape, stride or offset exceeds the kernel argument index type"
    plan_address_legal(I,(M,N),c[2],(c[3],c[4]),1) &&
        plan_address_legal(AI,(M,N),c[2],(c[3],c[4]),sizeof(Tc)) ||
        return "output span exceeds the epilogue index type"
    plan_control_legal(tile,M,N,K,splits) || return "tile or split control arithmetic exceeds the kernel index type"
    if splits>1
        partial_elements=Int128(M)*N*splits
        partial_elements<=typemax(I) && partial_elements*sizeof(Float32)<=typemax(AI) ||
            return "split partial planes exceed the epilogue index type"
    end
    all(>=(0),(a[3],a[4],b[3],b[4])) || return "negative operand strides have no plan address lowering"
    plan_address_legal(AI,(K,N),b[2],(b[3],b[4]),sizeof(Tb)) &&
        plan_address_legal(AI,logical_shape(plan.copy_b.map),1,(b[4],b[3]),sizeof(Tb)) ||
        return "operand span exceeds backend address arithmetic"
    nothing
end

"""
    prepare_plan(plan, C, A, B; splits = 1, β = 0, device) -> PreparedPlan

The host proof of one operation for `plan`: its refusals ([`plan_refusal`](@ref)) thrown as
[`UnsupportedPlan`](@ref), else its 16-byte copies and uniform copy bases proved.
"""
function prepare_plan(plan::GemmPlan,C,A,B; splits::Int=1,β=0f0,
                      device=Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])))
    facts=plan_facts(device,plan)
    reason=plan_refusal(plan,C,A,B,splits,facts,β)
    reason===nothing || throw(UnsupportedPlan(reason))
    proved_plan(plan,A,B,facts.address_index)
end
function proved_plan(plan,A,B,::Type{AI}) where AI
    a=gemmstrides(A); b=gemmstrides(B)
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
prepared_recipe(::PreparedPlan{P}) where P = P

"""
    launch(plan, C, A, B; α = 1, β = 0, bias = nothing, epi = identity, static = false,
           splits = 1, partials = nothing) -> KernelLaunch

`C = epi.(α * A * B + β * C .+ bias)` by `plan` (a [`GemmPlan`](@ref), or a prepared one).
Operand offsets and strides from `gemmstrides`. `static=true` compiles the kernel for this
shape and these strides. A split product writes `partials` (M x N x splits, Float32).
"""
function launch(plan::GemmPlan,C,A,B;splits::Int=1,β=0f0,kwargs...)
    launch(prepare_plan(plan,C,A,B;splits,β),C,A,B;splits,β,kwargs...)
end
launch(p::PreparedPlan,C,A,B;kwargs...) =
    launch(p,gemmstrides(C),gemmstrides(A),gemmstrides(B),checkdims(C,A,B);kwargs...)

"""
    launch(prepared, c, a, b, (M, N, K), source = (); offset_a = nothing, biasdim = Val(1), kwargs...) -> KernelLaunch

The launch of operands given as `gemmstrides` tuples `(base, offset, row stride, column
stride)`, the bias along C's dimension `biasdim`. `source` holds the run-time entries of A's
source beyond its strides ([`source_names`](@ref)), and `offset_a` the
[`bounded_offset_type`](@ref) of its bounded loads where the source states its own.
"""
function launch(::PreparedPlan{P,VA,VB,UA,UB,AI},c::Tuple,a::Tuple,b::Tuple,(M,N,K),source::Tuple=();
                α=1f0,β=0f0,bias=nothing,biasdim::Val=Val(1),epi=identity,static::Bool=false,splits::Int=1,
                partials=nothing,offset_a=nothing,batch=nothing,
                device=Mantle.Device(Mantle.KernelAbstractions.get_backend(c[1]))) where {P,VA,VB,UA,UB,AI}
    tile=plan_tile(P); I=params(tile).I
    la=contiguous(a[3],a[4]); lb=contiguous(b[4],b[3])   # B's rows are n: stride b[4]
    la===:none && (la=:r); lb===:none && (lb=:k)
    reason=launch_refusal(P,M,N,K,c,β,splits,plan_facts(device,P))
    reason===nothing || throw(ArgumentError(reason))
    nblk=cld(M,bm(tile))*cld(N,bn(tile))
    # split K into `splits` ranges of whole K blocks, each into its own fp32 plane of
    # `partials` (M x N x splits); `reduce` sums them into C with the epilogue
    ksplit=splits==1 ? K : cld(cld(K,bk(tile)),splits)*bk(tile)
    if splits>1
        size(partials)==(M,N,splits) && eltype(partials)===Float32 ||
            throw(ArgumentError("split K needs Float32 partials of size $((M,N,splits))"))
        c=(partials,1,1,M)      # dense planes, element (i, j, s) at 1 + i + j*M + s*M*N
        α,β,bias,epi=1f0,0f0,nothing,identity
    end
    # Stores inside C, and into a split's plane, index the output in `I` (`store_expr`).
    plan_address_legal(I,splits==1 ? (M,N) : (M,N,splits),c[2],splits==1 ? (c[3],c[4]) : (c[3],c[4],M*N),1) ||
        throw(ArgumentError("the output's elements exceed the kernel index type $I"))
    so=!mapped_matrix(P) && !shared_matrix_operands(P) && shared_output(P,eltype(c[1]),wideok(c,(c[3],c[4])),K)
    # gemmstrides' offsets are 1-based: element (i, j), from 0, at base[o + i*rs + j*cs]
    # `static`: the shape and strides as `Val`s, one kernel per shape (`shape_bindings`)
    shape=(M,N,K,c[2],c[3],c[4],a[2],a[3],a[4],b[2],b[3],b[4],ksplit,splits==1 ? 0 : M*N)
    divisors=grid_divisors(P,M,N,splits)
    shape_args = static ? (map(x->Val(I(x)),(shape...,divisors...))...,map(static_entry,source)...) :
                          (map(I,shape)...,map(x->Mantle.FastDiv32(I(x)),divisors)...,source...)
    batch === nothing || (shape_args = (shape_args..., batch))
    args=(c[1],a[1],b[1],bias,biasdim,epi,Val(la),Val(lb),Val(VA),Val(VB),plan_flag(so),plan_flag(splits>1),
          shape_args,epilogue_scale(Float32(α)),epilogue_beta(Float32(β)))
    vector=if shared_matrix_operands(P)
        eltype(c[1]) === Float16 && c[3] == 1 && iseven(M) && iseven(c[2] - 1) &&
            iseven(c[4]) && Mantle.basealignment(c[1]) >= sizeof(UInt32)
    else
        vector_output(P,c[1],c[2],c[3],c[4],splits==1 ? 0 : M*N)
    end
    # A guarded tile's bounded loads and stores take byte offsets from a block's or the output
    # tile's origin, 32-bit where the host proves them so.
    BO=bounded_offsets(tile,(M,N,K),a,b,c,eltype(a[1]),eltype(b[1]),eltype(c[1]))
    offset_a===nothing || (BO=Tuple{offset_a,fieldtypes(BO)[2:3]...})
    KernelLaunch(gemm_kernel(Val(P),Val(UA),Val(UB),plan_flag(vector),AI,BO),args,splits*nblk*wgsize(tile),wgsize(tile))
end
# A run-time entry of a source as the constant a kernel compiled for one shape binds.
static_entry(x)=x
static_entry(x::Integer)=Val(x)
static_entry(x::Mantle.FastDiv32)=Val(Int(x.d))
# Literal branches keep the kernel types of 32-bit bounded offsets inferable (see
# `plan_flag`); a launch with 64-bit ones builds its kernel type at run time.
@inline function gemm_kernel(::Val{P},::Val{UA},::Val{UB},::Val{VC},::Type{AI},::Type{BO}) where {P,UA,UB,VC,AI,BO}
    GemmKernel{P,UA,UB,VC,AI,BO}()
end
