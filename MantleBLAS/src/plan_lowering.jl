# A bounded recipe is selected from its pipeline semantics, not backend identity.
function bounded_reference_pipeline(plan)
    p=params(plan_config(plan)); pp=pipeline_params(plan.pipeline)
    mapped_matrix(plan) && p.EXACT && p.ST in (1,2) && p.KA in (1,2) &&
        (p.STM,p.STN,p.WM,p.WN)==(4,4,2,2) &&
        pp==(;buffers=p.ST,phases=p.KA,operand_slots=1,prefetch=true)
end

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
    expected=MatrixPlan(p.AT;replication=(p.STM,p.STN,p.KA))
    if mapped_matrix(plan)
        mp=matrix_params(plan.matrix)
        p.AT===Coop && mp.atom===p.AT && mp.replication==(p.STM,p.STN,p.KA) &&
            (p.STM,p.STN,p.WM,p.WN)==(4,4,2,2) && mp.interleave==(4,2) ||
            throw(UnsupportedPlan("mapped reference matrix tiling must be 4×4 atoms in 2×2 subgroups"))
    else
        typeof(plan.matrix)===typeof(expected) || throw(UnsupportedPlan(
            "matrix orientation/interleaving requires a mapped matrix-load capability"))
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
        domain=map(_layout_size,layout_shape(copy.map.layout))
        domain[1]==wgsize(cfg) && domain[2]==copy_width(copy) && copy_width(copy)%4==0 &&
            (copy_width(copy)%sw==0 || sw%copy_width(copy)==0) ||
            throw(UnsupportedPlan("copy domain must use one workgroup and whole shared vectors"))
        canonical=operand_copy_plan(cfg,op,Float16)
        typeof(copy.source)===typeof(Layout((R,K),(RuntimeStride{1}(),RuntimeStride{2}()))) ||
            throw(UnsupportedPlan("source memory map must preserve the supplied operand strides"))
        validate_copy(copy;runtime_strides=(1,R),source_elements=R*K,
            destination_elements=plan_storage(plan)[op===:A ? 1 : 2])
        for k in 0:K-1,r in 0:R-1
            mapped_matrix(plan) && continue
            copy.destination((r,k))==canonical.destination((r,k)) || throw(UnsupportedPlan(
                "shared memory map needs a matching mapped matrix loader"))
        end
        chunk=min(sw,copy_width(copy))
        for rep in 0:domain[3]-1,t in 0:domain[1]-1,v in 0:chunk:domain[2]-1
            dst=destination_offset(copy,t,v,rep)
            dst%chunk==0 && all(j->destination_offset(copy,t,v+j,rep)==dst+j,0:chunk-1) ||
                throw(UnsupportedPlan("copy destination scatters within a shared vector"))
        end
        repetition_offsets(copy,sw)
    end
    true
end

# A flat runtime-strided source is linear in its coordinates, so a uniform
# coordinate delta is a workgroup-uniform element offset.
linear_source(::Layout{S,D}) where {S,D} = S isa Tuple && all(x->x isa Integer,S)
linear_source(source) = false
function uniform_delta(f,threads)
    deltas=Set(f(t) for t in 0:threads-1)
    length(deltas)==1 || throw(UnsupportedPlan("copy repetitions do not differ uniformly across the workgroup"))
    only(deltas)
end
"""Generation-time proof for a `bases=:shared` copy: per repetition, the logical
coordinate delta from repetition 0 and, for every stored shared vector of `sw`
elements, the destination delta in whole vectors. Every thread must agree."""
function shared_repetition_offsets(copy,sw)
    linear_source(copy.source) || throw(UnsupportedPlan("shared copy bases require a linear source layout"))
    threads,values,repeats=map(_layout_size,layout_shape(copy.map.layout))
    chunk=min(copy_width(copy),sw)
    chunk==sw || throw(UnsupportedPlan("shared copy bases require whole shared-vector stores"))
    map(0:repeats-1) do rep
        coordinate=uniform_delta(t->copy.map(t,0,rep).-copy.map(t,0,0),threads)
        destination=map(Tuple(0:chunk:values-1)) do value
            delta=uniform_delta(t->destination_offset(copy,t,value,rep)-destination_offset(copy,t,0,0),threads)
            delta%sw==0 || throw(UnsupportedPlan("shared copy destinations must differ by whole shared vectors"))
            delta÷sw
        end
        (;coordinate,destination)
    end
end
repetition_offsets(copy,sw)=copy_bases(copy)===:shared ? shared_repetition_offsets(copy,sw) : nothing

# The plan's coordinate map, runtime source layout and static shared layout are
# consumed here. No staging address comes from Config's old thread equations.
# `address` is the operand's host-proved CopyAddress; `AI` the address index type.
function planned_copy_program(plan, op, cont, mode, Tg, address::CopyAddress, AI=Int64)
    cfg=plan_config(plan); I=params(cfg).I; sw=sharedwidth(cfg)
    copy=op===:A ? plan.copy_a : plan.copy_b
    cp=QuoteNode(copy); V=copy_width(copy); chunk=min(V,sw); W=V÷chunk
    domain=map(_layout_size,layout_shape(copy.map.layout))
    s,X=op===:A ? (:sA,:A) : (:sB,:B)
    xo,xr,xk,r0,RT=op===:A ? (:ao,:ar,:ac,:tm,:M) : (:bo,:bc,:br,:tn,:N)
    setup=quote end; fetches=Expr[]; stores=Expr[]
    offsets=repetition_offsets(copy,sw)
    firstlo=Symbol(op,mode,:planlo,0); firstsi=Symbol(op,mode,:plansi,0,:_,0)
    base=Symbol(op,mode,:planbase); origin=copy_origin(address,xo,r0,xr)
    mode===:vec && push!(setup.args,copy_base(address,base,X,origin))
    for rep in 0:domain[3]-1
        fetch=quote end; store=quote end
        lo=Symbol(op,mode,:planlo,rep); vals=Symbol(op,mode,:planvalues,rep)
        if offsets===nothing || rep==0
            # Host proof established the byte range; truncation carries that proof
            # without introducing a redundant device-side conversion exception.
            push!(setup.args,:($lo = $(lane_offset(address,:(source_offset($cp,tid,$I(0),$I($rep),($AI($xr),$AI($xk)))),sizeof(Tg)))))
            lane,deltas=lo,()
        else
            dr,dk=offsets[rep+1].coordinate
            lane,deltas=firstlo,((dr,xr),(dk,xk))
        end
        if mode===:vec
            ptr=copy_pointer(address,base,X,origin,(:kf,xk),deltas,lane,sizeof(Tg))
            if V*sizeof(Tg)==8 && Tg===Float16
                push!(fetch.args,:($vals=(tosmem($(stagingtype(cfg)),plan_load8($ptr)),)))
            else
                loader=prefetch_staging(cfg) ? :readonly16 : :load16
                push!(fetch.args,:($vals=stagevectors($cfg,$Tg,$loader($ptr))))
            end
        end
        for w in 0:W-1
            si=Symbol(op,mode,:plansi,rep,:_,w); v=Symbol(op,mode,:planv,rep,:_,w)
            push!(setup.args,offsets===nothing || rep==w==0 ?
                :($si=$I(1)+destination_offset($cp,tid,$I($(w*chunk)),$I($rep))÷$I($sw)) :
                :($si=$firstsi+$I($(offsets[rep+1].destination[w+1]))))
            if mode===:vec
                push!(fetch.args,:($v=$vals[$(w+1)]))
            else
                elements=Any[]
                for j in 0:chunk-1
                    value=w*chunk+j
                    coords=:(($cp).map(tid,$I($value),$I($rep)))
                    src=:(source_offset($cp,tid,$I($value),$I($rep),($AI($xr),$AI($xk))))
                    index=:($AI($xo)+$AI($r0)*$AI($xr)+$AI(kf)*$AI($xk)+$src)
                    x=:(@inbounds $(stagingtype(cfg))($X[$index]))
                    mode===:guarded && (x=:(($r0+$coords[1]<$RT && kf+$coords[2]<K) ? $x : zero($(stagingtype(cfg)))))
                    push!(elements,x)
                end
                packed=chunk==8 ? Expr(:tuple,[:(packhalves($(elements[j]),$(elements[j+1]))) for j in 1:2:8]...) :
                    Expr(:tuple,[:(VecElement($x)) for x in elements]...)
                push!(fetch.args,:($v=$packed))
            end
            if chunk==sw
                push!(store.args,:(@inbounds $s[$si+off]=$v))
            else
                scalaroff=:(off*$I($sw)+destination_offset($cp,tid,$I($(w*chunk)),$I($rep)))
                push!(store.args,:(plan_store_part!(pointer($s),$scalaroff,$v,$(stagingtype(cfg)))))
            end
        end
        push!(fetches,fetch); push!(stores,store)
    end
    (;setup,fetches=Tuple(fetches),stores=Tuple(stores))
end

function planned_staging(args...)
    program=planned_copy_program(args...)
    program.setup,Expr(:block,program.fetches...),Expr(:block,program.stores...)
end
@inline plan_load8(p::Union{Ptr,Core.LLVMPtr}) =
    Shaders.invariant_pointerref(Mantle.retype_pointer(V4h,p),0,Val(8))
@inline plan_load8(p) = unsafe_load(Mantle.retype_pointer(V4h,p))

@inline function plan_store_part!(ptr,scalaroff,value,::Type{T}) where T
    p=Mantle.retype_pointer(typeof(value),ptr+scalaroff*oftype(scalaroff,sizeof(T)))
    unsafe_store!(p,value)
    nothing
end

include("reference_pipeline.jl")

"The kernel body a plan generates, for the operand layouts and element types of one launch."
function planned_gemm_body(P,UA,UB,AI,LA,LB,VA,VB,SO,TA,TB,SPLIT)
    cfg=plan_config(P); AA=copy_address(UA,AI); AB=copy_address(UB,AI)
    gemm_body(cfg,LA,LB,VA,VB,SO,TA,TB,SPLIT;
        staging_emitter=(c,op,cont,mode,T)->planned_staging(P,op,cont,mode,T,op===:A ? AA : AB,AI),
        multiply_body=mapped_matrix(P) ? mapped_multiply_body(P) : MultiplyBody(cfg),
        epilogue_body=mapped_matrix(P) ? mapped_epilogue_body(P,AI) : nothing,
        shared_lengths=(plan_smem_len(P,:A),plan_smem_len(P,:B)),scratch_size=plan_scratch_bytes(P),
        allocation_body=shared_allocation(plan_placement(P),cfg),
        kloop_body=bounded_reference_pipeline(P) ? reference_pipeline_body(P,LA,LB,VA,VB,TA,TB,AA,AB,AI,:(Shaders.compiler_phase_boundary())) : nothing)
end

# UniformA/UniformB: the host proved UniformBase copy addressing for that operand.
struct PlannedGemmKernel{Plan,UniformA,UniformB,AddressIndex} <: Function end
@generated function (::PlannedGemmKernel{P,UA,UB,AI})(C,A,B,bias,epi,::Val{LA},::Val{LB},::Val{VA},::Val{VB},::Val{SO},::Val{SPLIT},
        M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps,α,β) where {P,UA,UB,AI,LA,LB,VA,VB,SO,SPLIT}
    cfg=plan_config(P); I=params(cfg).I
    names=(:M,:N,:K,:co,:cr,:cc,:ao,:ar,:ac,:bo,:br,:bc,:ksplit,:ps)
    types=(M,N,K,co,cr,cc,ao,ar,ac,bo,br,bc,ksplit,ps)
    statics=[:($n=$(I(t.parameters[1]))) for (n,t) in zip(names,types) if t<:Val]
    body=planned_gemm_body(P,UA,UB,AI,LA,LB,VA,VB,SO,eltype(A),eltype(B),SPLIT)
    quote
        $(statics...)
        $body
    end
end

@generated function validated_plan(::Val{P}) where P
    validate_plan(P)
    :(true)
end
