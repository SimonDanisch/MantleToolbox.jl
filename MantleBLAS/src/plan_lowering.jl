# A bounded recipe is selected from its pipeline semantics, not backend identity.
function bounded_reference_pipeline(plan)
    p=params(plan_config(plan)); pp=pipeline_params(plan.pipeline)
    mapped_matrix(plan) && p.EXACT && p.ST in (1,2) && p.KA in (1,2) &&
        (p.STM,p.STN,p.WM,p.WN)==(4,4,2,2) &&
        pp==(;buffers=p.ST,phases=p.KA,operand_slots=1,prefetch=true)
end

"""
    reuses_operand_slot(plan) -> Bool

Whether `plan` loads a later phase's operands into a slot an earlier phase still uses:
a bounded reference pipeline of more phases than operand slots. Only
`Shaders.compiler_phase_boundary` keeps those loads behind the earlier phase's matrix
updates, so the plan's operand-slot budget needs a device that implements it. The
copy-cadence boundaries every reference schedule places are hints that lower to
nothing elsewhere, as in the Config prefetch loop.
"""
reuses_operand_slot(plan) = bounded_reference_pipeline(plan) &&
    (pp = pipeline_params(plan.pipeline); pp.phases > pp.operand_slots)

validate_shared_placement(plan,::Tuple)=true
# Only the reference pipeline lowering addresses buffers through explicit bases.
function validate_shared_placement(plan,arena::SharedArena)
    cfg=plan_config(plan); sw=sharedwidth(cfg)
    check_shared_arena(arena)
    bounded_reference_pipeline(plan) ||
        throw(UnsupportedPlan("an explicit shared arena requires the bounded reference pipeline lowering"))
    shared_buffer_count(arena)==params(cfg).ST ||
        throw(UnsupportedPlan("a shared arena must place exactly one region per pipeline buffer"))
    arena_elements(arena)%sw==0 && all(x->x%sw==0,(shared_offset(arena,op,i) for op in (:A,:B),i in 0:shared_buffer_count(arena)-1)) ||
        throw(UnsupportedPlan("shared arena offsets must be whole storage vectors"))
    true
end

"Check every invariant required by the current opaque matrix-load lowering."
function validate_plan(plan::GemmPlan)
    cfg=plan_config(plan); p=params(cfg)
    mp=mma_params(plan.matrix)
    mp.atom===MatrixAtom(p.AT;transposed=atom_transposed(mp.atom)) && mp.subgroups==(p.WM,p.WN) &&
        mp.atoms==(p.STM,p.STN,p.KA) || throw(UnsupportedPlan("the tiled MMA must tile the configuration's atom"))
    if mapped_matrix(plan)
        p.AT===Coop && (p.STM,p.STN,p.WM,p.WN)==(4,4,2,2) && bundled_output_rows(plan.matrix) ||
            throw(UnsupportedPlan("mapped reference matrix tiling must be 4×4 atoms in 2×2 subgroups whose row fragments are adjacent"))
    end
    pp=pipeline_params(plan.pipeline)
    (pp == (;buffers=p.ST,phases=p.KA,operand_slots=p.KA,prefetch=prefetch_staging(cfg)) ||
        bounded_reference_pipeline(plan)) ||
        throw(UnsupportedPlan("requested operand-slot lifetime or shared pipeline has no lowering"))
    validate_traversal(plan)
    all(n->n>0 && n%sharedwidth(cfg)==0,plan_storage(plan)) ||
        throw(ArgumentError("shared storage extents must contain whole storage vectors"))
    validate_shared_placement(plan,plan_placement(plan))
    if !mapped_matrix(plan)
        plan_storage(plan)==(smem_len(cfg,:A)*sharedwidth(cfg),smem_len(cfg,:B)*sharedwidth(cfg)) ||
            throw(UnsupportedPlan("opaque matrix lowering requires its original shared allocation"))
    end
    for (op,copy) in ((:A,plan.copy_a),(:B,plan.copy_b))
        R=op===:A ? bm(cfg) : bn(cfg); K=bk(cfg); sw=sharedwidth(cfg)
        logical_shape(copy.map)==(R,K) || throw(ArgumentError("copy logical shape differs from matrix tile"))
        domain=map(shape_size,layout_shape(copy.map.layout))
        domain[1]==wgsize(cfg) && domain[2]==copy_width(copy) && copy_width(copy)%4==0 &&
            (copy_width(copy)%sw==0 || sw%copy_width(copy)==0) ||
            throw(UnsupportedPlan("copy domain must use one workgroup and whole shared vectors"))
        copy_bounds(copy)===copy_bounds(p.EXACT) ||
            throw(UnsupportedPlan("a copy's bounds policy must be its configuration's: guarded exactly where the tiles are not exact"))
        canonical=operand_copy_plan(cfg,op,Float16)
        typeof(copy.source)===typeof(operand_source((R,K))) ||
            throw(UnsupportedPlan("source memory map must preserve the supplied operand strides"))
        validate_copy(copy;runtime_strides=(1,R),source_elements=R*K,
            destination_elements=plan_storage(plan)[op===:A ? 1 : 2])
        for k in 0:K-1,r in 0:R-1
            mapped_matrix(plan) && continue
            copy.destination((r,k))==canonical.destination((r,k)) || throw(UnsupportedPlan(
                "shared memory map needs a matching mapped matrix loader"))
        end
        shared_stores(copy,sw)
        repetition_offsets(copy,sw)
    end
    true
end

# A flat runtime-strided source is linear in its coordinates, so a uniform
# coordinate delta is a workgroup-uniform element offset.
linear_source(::Layout{S,D}) where {S,D} = S isa Tuple && all(x->x isa Integer,S)
linear_source(source) = false
agree(f,threads)=allequal(f(t) for t in 0:threads-1)
function uniform_delta(f,threads)
    agree(f,threads) || throw(UnsupportedPlan("copy repetitions do not differ uniformly across the workgroup"))
    f(0)
end
# Thread `t`'s stores of `unit` consecutive shared elements, each the (repetition, value)
# sources of its elements in destination order, or nothing where an aligned group a
# thread writes is not complete in its own values.
function store_pattern(copy,t,unit)
    threads,values,repeats=map(shape_size,layout_shape(copy.map.layout))
    at=Dict(destination_offset(copy,t,v,q)=>(q,v) for q in 0:repeats-1 for v in 0:values-1)
    starts=sort!(unique(d-mod(d,unit) for d in keys(at)))
    all(s->all(i->haskey(at,s+i),0:unit-1),starts) || return nothing
    [[at[s+i] for i in 0:unit-1] for s in starts]
end
store_unit_fits(copy,unit)=all(t->store_pattern(copy,t,unit)!==nothing,0:shape_size(first(layout_shape(copy.map.layout)))-1)
"The widest store of at most `sw` elements, at least `smallest`, that every thread fills; 0 if none."
function widest_store(copy,sw;smallest=2)
    for unit in (sw>>i for i in 0:trailing_zeros(sw)-trailing_zeros(smallest))
        store_unit_fits(copy,unit) && return unit
    end
    0
end

"""
    shared_stores(copy, sw) -> (stores, unit)

How a thread stores its copied values into shared memory, the same for every thread:
`unit` elements per store, the copy's [`SharedStore`](@ref) width, or by default the
widest of `sw`, `sw÷2`, ..., 2 for which every aligned group a thread writes is complete
in its own values. Each store, in destination order, lists the (repetition, value)
sources of its consecutive elements and `ready`, the repetition after whose fetch it is
issued. A `direct` store is one repetition's whole fetched chunk; any other extracts its
elements, gathering values of several repetitions where the destination interleaves
them, as the two K values of a register in a paired layout. A store's destination is
its first source's.
"""
function shared_stores(copy,sw)
    threads=shape_size(first(layout_shape(copy.map.layout)))
    chunk=min(copy_width(copy),sw)
    unit=something(copy_store_width(copy),widest_store(copy,sw))
    unit==0 && throw(UnsupportedPlan("copy destination scatters within a shared vector"))
    unit<=sw && store_unit_fits(copy,unit) ||
        throw(UnsupportedPlan("the shared store atom does not fit the copy's destination"))
    common=store_pattern(copy,0,unit)
    all(t->store_pattern(copy,t,unit)==common,1:threads-1) ||
        throw(UnsupportedPlan("threads store their copied values in different shared patterns"))
    stores=map(common) do sources
        q,v=first(sources)
        direct=unit==chunk && v%chunk==0 && sources==[(q,v+i) for i in 0:unit-1]
        (;sources,ready=maximum(first,sources),direct)
    end
    stores,unit
end

"""Whether a copy's stores need a compiler boundary after each repetition's: its store
atom is narrower than the widest store its threads fill, so the backend would merge
neighbouring repetitions' stores back into wider ones through register moves (LLVM
merged the single-element K16 stores into register pairs, 10 v_mov_b16 per tile on
gfx1151, the moves the narrow atom avoids)."""
fenced_stores(copy,sw)=(w=copy_store_width(copy); w!==nothing && w<widest_store(copy,sw;smallest=1))

"""Generation-time proof for a [`UniformRepetitions`](@ref) copy: per repetition the logical
coordinate delta from repetition 0, and per store of [`shared_stores`](@ref) the
destination delta, in elements, from the `reference` store, the one whose first
source is fetched first. Every thread must agree."""
function shared_repetition_offsets(copy,sw)
    linear_source(copy.source) || throw(UnsupportedPlan("shared copy bases require a linear source layout"))
    threads,values,repeats=map(shape_size,layout_shape(copy.map.layout))
    stores,unit=shared_stores(copy,sw)
    coordinate=map(rep->uniform_delta(t->copy.map(t,0,rep).-copy.map(t,0,0),threads),Tuple(0:repeats-1))
    reference=argmin(n->first(stores[n].sources),eachindex(stores))
    q0,v0=first(stores[reference].sources)
    destination=map(Tuple(stores)) do store
        q,v=first(store.sources)
        uniform_delta(t->destination_offset(copy,t,v,q)-destination_offset(copy,t,v0,q0),threads)
    end
    (;coordinate,destination,reference)
end
"""Whether every thread agrees on each repetition's source coordinate delta and each
store's destination delta, as [`UniformRepetitions`](@ref) needs."""
function uniform_repetitions(copy,sw)
    threads,values,repeats=map(shape_size,layout_shape(copy.map.layout))
    stores,unit=shared_stores(copy,sw)
    q0,v0=first(stores[argmin(n->first(stores[n].sources),eachindex(stores))].sources)
    all(rep->agree(t->copy.map(t,0,rep).-copy.map(t,0,0),threads),0:repeats-1) &&
        all(store->(f=first(store.sources); agree(t->destination_offset(copy,t,f[2],f[1])-destination_offset(copy,t,v0,q0),threads)),stores)
end
repetition_offsets(copy,sw)=repetition_offsets(copy_repetitions(copy),copy,sw)
repetition_offsets(::UniformRepetitions,copy,sw)=shared_repetition_offsets(copy,sw)
repetition_offsets(::LaneRepetitions,copy,sw)=nothing

# The plan's coordinate map, runtime source layout and static shared layout are
# consumed here. No staging address comes from Config's old thread equations.
# `address` is the operand's host-proved CopyAddress; `AI` the address index type;
# `access` the BlockAccess of the blocks the program copies, which a guarded copy alone
# lowers past Interior.
function planned_copy_program(plan, op, cont, mode, Tg, address::CopyAddress, AI=Int64, access::BlockAccess=Interior())
    cfg=plan_config(plan); I=params(cfg).I; sw=sharedwidth(cfg)
    copy=op===:A ? plan.copy_a : plan.copy_b
    lowers(copy_bounds(copy),access) ||
        throw(UnsupportedPlan("an unguarded copy has no $(nameof(typeof(access))) blocks"))
    cp=QuoteNode(copy); V=copy_width(copy); chunk=min(V,sw); W=V÷chunk
    domain=map(shape_size,layout_shape(copy.map.layout))
    s,X=op===:A ? (:sA,:A) : (:sB,:B)
    xo,xr,xk,r0,RT=op===:A ? (:ao,:ar,:ac,:tm,:M) : (:bo,:bc,:br,:tn,:N)
    setup=quote end; fetches=Expr[]; stores=[quote end for _ in 1:domain[3]]
    planned_stores,unit=shared_stores(copy,sw)
    offsets=repetition_offsets(copy,sw)
    tag=access_tag(access)
    firstlo=Symbol(op,mode,tag,:planlo,0)
    base=Symbol(op,mode,tag,:planbase); origin=copy_origin(address,xo,r0,xr)
    tile=(;cfg,I,AI,Tg,address,X,xo,xr,xk,r0,RT,V,cp,origin,base,vec=mode===:vec,
          direction=copy_access_metadata(copy).direction,
          rowbase=Symbol(op,mode,tag,:planrowbase),last=Symbol(op,mode,tag,:planlast))
    push!(setup.args,planned_block_setup(access,tile))
    # The fetched chunk holding value `v` of repetition `q`.
    fetched(q,v)=Symbol(op,mode,tag,:planv,q,:_,v÷chunk)
    # Store `n`'s destination: a shared vector index for whole-vector stores, else the
    # element offset of its first element.
    dest(n)=Symbol(op,mode,tag,:plansi,n)
    function store_setup(n,q,v)
        offsets===nothing || n==offsets.reference || return unit==sw ?
            :($(dest(n))=$(dest(offsets.reference))+$I($(offsets.destination[n]÷sw))) :
            :($(dest(n))=$(dest(offsets.reference))+$I($(offsets.destination[n])))
        unit==sw ? :($(dest(n))=$I(1)+destination_offset($cp,tid,$I($v),$I($q))÷$I($sw)) :
            :($(dest(n))=destination_offset($cp,tid,$I($v),$I($q)))
    end
    for rep in 0:domain[3]-1
        fetch=quote end
        lo=Symbol(op,mode,tag,:planlo,rep); vals=Symbol(op,mode,tag,:planvalues,rep)
        if offsets===nothing || rep==0
            # Host proof established the byte range; truncation carries that proof
            # without introducing a redundant device-side conversion exception.
            push!(setup.args,:($lo = $(lane_offset(address,:(source_offset($cp,tid,$I(0),$I($rep),($AI($xr),$AI($xk)))),sizeof(Tg)))))
            lane,deltas=lo,()
        else
            dr,dk=offsets.coordinate[rep+1]
            lane,deltas=firstlo,((dr,xr),(dk,xk))
        end
        mode===:vec && push!(fetch.args,:($vals=$(planned_vector_fetch(access,(;tile...,lane,deltas,rep)))))
        for w in 0:W-1
            v=Symbol(op,mode,tag,:planv,rep,:_,w)
            # Each store's destination, set up with its first source's chunk, in source
            # order so a shared-base reference precedes the stores offset from it.
            for n in sort(eachindex(planned_stores);by=n->first(planned_stores[n].sources))
                q,first_value=first(planned_stores[n].sources)
                (q,first_value÷chunk)==(rep,w) && push!(setup.args,store_setup(n,q,first_value))
            end
            if mode===:vec
                push!(fetch.args,:($v=$vals[$(w+1)]))
            else
                elements=Any[]
                for j in 0:chunk-1
                    push!(elements,planned_element_fetch(access,(;tile...,value=w*chunk+j,rep)))
                end
                packed=chunk==8 ? Expr(:tuple,[:(packhalves($(elements[j]),$(elements[j+1]))) for j in 1:2:8]...) :
                    Expr(:tuple,[:(VecElement($x)) for x in elements]...)
                push!(fetch.args,:($v=$packed))
            end
        end
        push!(fetches,fetch)
    end
    T=stagingtype(cfg)
    for (n,store) in enumerate(planned_stores)
        q,first_value=first(store.sources)
        value=if store.direct
            fetched(q,first_value)
        else
            elements=[:(shared_element($(fetched(sq,sv)),$(sv%chunk))) for (sq,sv) in store.sources]
            unit==sw==8 && T===Float16 ?
                Expr(:tuple,[:(packhalves($(elements[j]),$(elements[j+1]))) for j in 1:2:unit]...) :
                Expr(:tuple,[:(VecElement($x)) for x in elements]...)
        end
        push!(stores[store.ready+1].args,unit==sw ? :(@inbounds $s[$(dest(n))+off]=$value) :
            :(plan_store_part!(pointer($s),off*$I($sw)+$(dest(n)),$value,$T)))
    end
    fenced_stores(copy,sw) && foreach(block->push!(block.args,:(Shaders.compiler_phase_boundary())),stores)
    (;setup,fetches=Tuple(fetches),stores=Tuple(stores))
end


# What a plan's block access sets up once per tile (`block_setup` of the Config staging).
planned_block_setup(::Interior,t)=t.vec ? copy_base(t.address,t.base,t.X,t.origin) : nothing
planned_block_setup(::Residue,t)=nothing
function planned_block_setup(::Shifted,t)
    AI=t.AI; I=t.I
    t.vec || return nothing
    rows,ks=t.direction===:r ? (:($(t.RT)-$(t.r0)-$I($(t.V))),:(K-$I(1))) : (:($(t.RT)-$(t.r0)-$I(1)),:(K-$I($(t.V))))
    quote
        $(t.rowbase)=pointer($(t.X),$(t.origin))
        $(t.last)=$(shifted_last(t.address,rows,ks,t.xr,t.xk,sizeof(t.Tg)))
    end
end

# A block's bounded region: its origin, element (r0, kf), and its byte limit (residue_limit).
residue_origin(t)=(AI=t.AI; :(pointer($(t.X),$AI($(t.xo))+$AI($(t.r0))*$AI($(t.xr))+$AI(kf)*$AI($(t.xk)))))
residue_bound(t)=(AI=t.AI; :(residue_limit($AI($(t.RT)-$(t.r0)),$AI(K-kf),$AI($(t.xr)),$AI($(t.xk)),$(sizeof(t.Tg)))))

# One wide fetch of a repetition: the lane's offset `lane` and the repetition's uniform
# `deltas`, as the plan's shared vectors.
planned_vector_type(t)=t.V*sizeof(t.Tg)==8 && t.Tg===Float16 ? V4h : U4
planned_vectors(t,v)=planned_vector_type(t)===V4h ? :((tosmem($(stagingtype(t.cfg)),$v),)) : :(stagevectors($(t.cfg),$(t.Tg),$v))
function planned_vector_fetch(::Interior,t)
    ptr=copy_pointer(t.address,t.base,t.X,t.origin,(:kf,t.xk),t.deltas,t.lane,sizeof(t.Tg))
    planned_vector_type(t)===V4h && return planned_vectors(t,:(plan_load8($ptr)))
    loader=prefetch_staging(t.cfg) ? :readonly16 : :load16
    planned_vectors(t,:($loader($ptr)))
end
function planned_vector_fetch(::Shifted,t)
    ptr=shifted_pointer(t.address,t.rowbase,(:kf,t.xk),t.deltas,t.lane,sizeof(t.Tg),t.last)
    planned_vectors(t,planned_vector_type(t)===V4h ? :(plan_load8($ptr)) : :(load16($ptr)))
end
# The repetition's K predicate is its first value's: a vector along K lies wholly before
# or past K, which the host proved a multiple of its width.
function planned_vector_fetch(::Residue,t)
    AI=t.AI; I=t.I; bytes=sizeof(t.Tg)
    delta=[:(($d*$AI($bytes))%UInt32) for d in uniform_terms(AI,t.deltas)]
    offset=:(+($(t.lane)%UInt32,$(delta...)))
    k=:(($(t.cp)).map(tid,$I(0),$I($(t.rep)))[2])
    planned_vectors(t,:(Shaders.bounded_load($(planned_vector_type(t)),$(residue_origin(t)),
        ifelse($k<K-kf,$offset,OUTSIDE),$(residue_bound(t)))))
end

# One element fetch: value `value` of repetition `rep`, converted to the staging type.
function planned_element_index(t)
    AI=t.AI; I=t.I
    :(+($AI($(t.xo)),$AI($(t.r0))*$AI($(t.xr)),$AI(kf)*$AI($(t.xk)),
        source_offset($(t.cp),tid,$I($(t.value)),$I($(t.rep)),($AI($(t.xr)),$AI($(t.xk))))))
end
planned_element_fetch(::Interior,t)=:(@inbounds $(stagingtype(t.cfg))($(t.X)[$(planned_element_index(t))]))
# A shifted or residue element: a bounded load from the block's origin, one per access as
# CuTe predicates them; rows past the operand read what the limit lets them (they reach only
# dropped rows of C), a residue element past K reads zero.
function planned_element_offset(t)
    AI=t.AI; I=t.I
    :((source_offset($(t.cp),tid,$I($(t.value)),$I($(t.rep)),($AI($(t.xr)),$AI($(t.xk))))%UInt32)*UInt32($(sizeof(t.Tg))))
end
planned_element_fetch(::Shifted,t)=
    :($(stagingtype(t.cfg))(Shaders.bounded_load($(t.Tg),$(residue_origin(t)),$(planned_element_offset(t)),$(residue_bound(t)))))
function planned_element_fetch(::Residue,t)
    I=t.I
    k=:(($(t.cp)).map(tid,$I($(t.value)),$I($(t.rep)))[2])
    :($(stagingtype(t.cfg))(Shaders.bounded_load($(t.Tg),$(residue_origin(t)),ifelse($k<K-kf,$(planned_element_offset(t)),OUTSIDE),$(residue_bound(t)))))
end

# Element `i` (from zero) of a fetched shared vector, for a store that gathers several.
@inline shared_element(v::U4,i)=reinterpret(Float16,(v[(i>>1)+1].value>>(16*(i&1)))%UInt16)
@inline shared_element(v::NTuple{N,VecElement{T}},i) where {N,T}=v[i+1].value

@inline plan_load8(p::Union{Ptr,Core.LLVMPtr}) =
    Shaders.invariant_pointerref(Mantle.retype_pointer(V4h,p),0,Val(8))
@inline plan_load8(p) = unsafe_load(Mantle.retype_pointer(V4h,p))

@inline function plan_store_part!(ptr,scalaroff,value,::Type{T}) where T
    p=Mantle.retype_pointer(typeof(value),ptr+scalaroff*oftype(scalaroff,sizeof(T)))
    unsafe_store!(p,value)
    nothing
end

include("reference_pipeline.jl")

"""The kernel body a plan generates, for the operand layouts and element types of one
launch. `VC`: the host proved [`vector_output`](@ref) for the output it writes."""
function planned_gemm_body(P,UA,UB,VC,AI,LA,LB,VA,VB,SO,TA,TB,SPLIT)
    cfg=plan_config(P); AA=copy_address(UA,AI); AB=copy_address(UB,AI)
    gemm_body(cfg,LA,LB,VA,VB,SO,TA,TB,SPLIT;address_index=AI,bounds=copy_bounds(P.copy_a),
        staging_emitter=(c,op,cont,mode,T,access)->planned_copy_program(P,op,cont,mode,T,op===:A ? AA : AB,AI,access),
        multiply_body=mapped_matrix(P) ? mapped_multiply_body(P) : MultiplyBody(cfg),
        epilogue_body=mapped_matrix(P) ? mapped_epilogue_body(P,AI,VC) : nothing,
        shared_lengths=(plan_smem_len(P,:A),plan_smem_len(P,:B)),scratch_size=plan_scratch_bytes(P),
        allocation_body=shared_allocation(plan_placement(P),cfg),
        kloop_body=bounded_reference_pipeline(P) ? reference_pipeline_body(P,LA,LB,VA,VB,TA,TB,AA,AB,AI,:(Shaders.compiler_phase_boundary())) : nothing)
end

# UniformA/UniformB: the host proved UniformBase copy addressing for that operand;
# VectorC: it proved vector_output for the output the launch writes.
struct PlannedGemmKernel{Plan,UniformA,UniformB,VectorC,AddressIndex} <: Function end
@generated function (::PlannedGemmKernel{P,UA,UB,VC,AI})(C,A,B,bias,epi,::Val{LA},::Val{LB},::Val{VA},::Val{VB},::Val{SO},::Val{SPLIT},
        M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps,α,β) where {P,UA,UB,VC,AI,LA,LB,VA,VB,SO,SPLIT}
    cfg=plan_config(P); I=params(cfg).I
    names=(:M,:N,:K,:co,:cr,:cc,:ao,:ar,:ac,:bo,:br,:bc,:ksplit,:ps)
    types=(M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps)
    statics=[:($n=$(I(t.parameters[1]))) for (n,t) in zip(names,types) if t<:Val]
    body=planned_gemm_body(P,UA,UB,VC,AI,LA,LB,VA,VB,SO,eltype(A),eltype(B),SPLIT)
    quote
        $(statics...)
        $body
    end
end

@generated function validated_plan(::Val{P}) where P
    validate_plan(P)
    :(true)
end

# The layout algebra derives a reference recipe's plan once, when this method specializes
# on the recipe; calls return it as a constant. Defined after every function it calls.
@generated reference_plan(::Val{R}) where R = reference_plan(R...)
