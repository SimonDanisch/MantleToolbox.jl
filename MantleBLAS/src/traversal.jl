# K traversal changes source coordinates, independently of copy ownership and
# pipeline iteration count. All offsets are logical K elements, not bytes.

function stagger_step(traversal::TraversalPlan,depth::Integer,element_bytes::Integer)
    t=traversal_params(traversal)
    t.stagger isa Integer && t.stagger_stride isa Integer && t.stagger>0 && ispow2(t.stagger) || throw(UnsupportedPlan("stagger clicks must be a positive power of two"))
    depth>0 && element_bytes>0 && t.stagger_stride>=depth*element_bytes ||
        throw(UnsupportedPlan("stagger byte stride must cover at least one K tile"))
    # Tensile's shift is ceil(log2(stride/(DepthU*bytes_per_element))).
    step=nextpow(Int128(2),cld(Int128(t.stagger_stride),Int128(depth)*element_bytes))
    step<=typemax(Int) || throw(UnsupportedPlan("stagger step exceeds the host index type"))
    Int(step)
end

@inline function stagger_mask(::Val{Clicks},::Val{Step},iterations::I) where {Clicks,Step,I<:Integer}
    clicks=I(Clicks)
    while clicks>I(1) && iterations<clicks*I(Step)
        clicks=div(clicks,I(2))
    end
    clicks-I(1)
end

@inline function stagger_offset(clicks::Val,step::Val{Step},iterations::I,tile_m::I,depth::I) where {Step,I<:Integer}
    (tile_m & stagger_mask(clicks,step,iterations))*I(Step)*depth
end

"Rotate one in-range logical K coordinate without overflowing at k+rotation."
@inline function rotate_k(k::I,start::I,stop::I,rotation::I) where I<:Integer
    relative=k-start
    boundary=(stop-start)-rotation
    start+(relative>=boundary ? relative-boundary : relative+rotation)
end

function validate_traversal(plan::GemmPlan)
    cfg=plan_config(plan);p=params(cfg);t=traversal_params(plan.traversal)
    t.group==p.G || throw(UnsupportedPlan("traversal group must match the workgroup tile mapping"))
    if t.stagger==0
        t.stagger_stride==0 || throw(UnsupportedPlan("zero stagger requires zero stagger stride"))
        return true
    end
    # The reference pipeline lowering is the K loop that reads source K through
    # traversal_source_k; it rotates every recipe the same way (K16 and K32, one or two
    # shared buffers), as Tensile applies StaggerU to any DepthU (solution 38: K16, 99: K32).
    bounded_reference_pipeline(plan) || throw(UnsupportedPlan("K stagger requires the reference pipeline lowering"))
    step=stagger_step(plan.traversal,bk(cfg),sizeof(stagingtype(cfg)))
    Int128(step)*t.stagger<=div(Int128(typemax(p.I)),bk(cfg)) ||
        throw(UnsupportedPlan("stagger range exceeds the kernel index type"))
    true
end

function traversal_setup(plan)
    t=traversal_params(plan.traversal)
    t.stagger==0 && return nothing
    cfg=plan_config(plan);I=params(cfg).I;depth=bk(cfg)
    step=stagger_step(plan.traversal,depth,sizeof(stagingtype(cfg)))
    quote
        krotation=stagger_offset(Val($(t.stagger)),Val($step),(K-kstart)÷$I($depth),bi,$I($depth))
    end
end

function traversal_source_k(plan,logical_k::Expr)
    traversal_params(plan.traversal).stagger==0 && return logical_k
    :(rotate_k($logical_k,kstart,K,krotation))
end
