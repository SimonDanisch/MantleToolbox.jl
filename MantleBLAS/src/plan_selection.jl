# Plan selection: explicit rankings, tuning and the default plan of devices with
# mapped matrices (defaultplans). All cached proofs own only immutable descriptors,
# never GPU buffers.
mapped_capability(dev)=Shaders.supports_coopmat_mapped(dev,
    Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
recipe_shared_bytes(cfg::Type{<:Config})=smem_bytes(cfg)
recipe_shared_bytes(plan::GemmPlan)=shared_elements(plan_placement(plan),params(plan_config(plan)).ST)*
    sizeof(stagingtype(plan_config(plan)))+plan_scratch_bytes(plan)
measured_entry(choice)=MeasuredChoice(choice,recipe_shared_bytes(choice.config),wgsize(recipe_config(choice.config)))

is_plan_entry(x)=false
is_plan_entry(::GemmPlan)=true
is_plan_entry(::ExecutionChoice{<:GemmPlan})=true
has_plan_ranking(ranking)=any(is_plan_entry,ranking)
reusable_ranking(ranking::Union{Tuple,AbstractArray})=ranking
reusable_ranking(ranking)=Tuple(ranking)
rankedconfig(::GemmPlan,caps,M,N,K,Ta,Tb)=nothing

function executionlegal(choice::ExecutionChoice{<:GemmPlan},caps,M,N,K,Ta,Tb,guarded_output;
                        workgroup_bound_supported=false,mapped_supported=false,phase_supported=false,Tc=nothing)
    plan=choice.config;cfg=plan_config(plan);p=params(cfg);bound=choice.workgroup_bound
    bound===nothing || (workgroup_bound_supported && wgsize(cfg)<=bound<=caps.workgrouplimit) || return false
    recipe_shared_bytes(plan)<=caps.sharedbudget && wgsize(cfg)<=caps.workgrouplimit || return false
    supported(atomof(cfg),caps,Ta,Tb) || return false
    isexact(cfg) && !(M%bm(cfg)==N%bn(cfg)==K%bk(cfg)==0) && return false
    if mapped_matrix(plan)
        mapped_supported && Tc in (Float16,Float32) || return false
    else
        legal(cfg,Ta) && legal(cfg,Tb) || return false
        choice.splits==1 && atomof(cfg)<:Cooperative && isexact(cfg) && guarded_output && return false
    end
    reuses_operand_slot(plan) && !phase_supported && return false
    choice.splits>1 && (p.ST!=1 || traversal_params(plan.traversal).stagger>0) && return false
    true
end

function prepare_execution(choice::ExecutionChoice{<:Type{<:Config}},dev,C,A,B,M,N,K;β=0f0)
    executionlegal(choice,Mantle.caps(dev),M,N,K,eltype(A),eltype(B),guardedoutput(gemmstrides(C),β);
        workgroup_bound_supported=supports_workgroup_bound(dev)) ? choice : nothing
end
function prepare_execution(choice::ExecutionChoice{R},dev,C,A,B,M,N,K;β=0f0) where {R<:GemmPlan}
    executionlegal(choice,Mantle.caps(dev),M,N,K,eltype(A),eltype(B),guardedoutput(gemmstrides(C),β);
        Tc=eltype(C),workgroup_bound_supported=supports_workgroup_bound(dev),
        mapped_supported=mapped_capability(dev),phase_supported=Shaders.supports_compiler_phase_boundary(dev)) || return nothing
    proof=try
        prepare_plan(choice.config,C,A,B;splits=choice.splits,device=dev)
    catch err
        # An explicit ranking may contain structurally unsupported or address-
        # illegal recipes. Unexpected implementation errors must still surface.
        (err isa UnsupportedPlan || err isa ArgumentError) || rethrow()
        return nothing
    end
    ExecutionChoice{R,typeof(proof)}(choice.config,choice.splits,choice.workgroup_bound,proof)
end

# Uses TUNED.lock. Keeping this separate preserves the existing Config-only
# CHOSEN fast path and prevents exact proofs being reused under its coarse key.
const PLAN_RANKED=(devices=WeakKeyDict{Mantle.Device,Dict{Any,ExecutionChoice}}(),)
function select_plan_ranking(dev,C,A,B,M,N,K,ranking;α=1f0,β=0f0,bias=nothing,epi=identity)
    Mantle.refuseretired(dev)
    entries_key=(Tuple(ranking),measuredkey(dev,C,A,B,M,N,K),guardedoutput(gemmstrides(C),β))
    lock(TUNED.lock) do
        cache=get!(() -> Dict{Any,ExecutionChoice}(),PLAN_RANKED.devices,dev)
        get!(cache,entries_key) do
            caps=Mantle.caps(dev);layouts=inputlayouts(A,B)
            for entry in ranking
                choice=if entry isa ExecutionChoice
                    entry
                elseif entry isa GemmPlan
                    ExecutionChoice(entry,1)
                else
                    cfg=rankedconfig(entry,caps,M,N,K,eltype(A),eltype(B))
                    cfg===nothing && continue
                    cfg=operandconfig(cfg,caps,eltype(A),eltype(B),layouts)
                    ExecutionChoice(executionconfig(cfg,caps,M,N,K,eltype(A),eltype(B),guardedoutput(gemmstrides(C),β))...)
                end
                selected=prepare_execution(choice,dev,C,A,B,M,N,K;β)
                selected===nothing || return selected
            end
            chooseexecution(caps,M,N,K,eltype(A),eltype(B);Tc=eltype(C),layouts,
                guarded_output=guardedoutput(gemmstrides(C),β),
                workgroup_bound_supported=supports_workgroup_bound(dev))
        end
    end
end

# The K32 one-buffer reference plan with tile order 2 and no K stagger, bounded to its
# workgroup, ran 17-54% above the Config policy on gfx1151 at all 13 fp16 shapes
# measured from 512^3 to 4096^3, rectangles included, and within 3% of the fastest
# measured kernel at 8 of them. select_plan_ranking proves it per operation and keeps
# the Config policy where it does not apply (ragged shapes, unaligned operands).
# Without a compiler bound the plan ran at 4 TFLOPS there.
function defaultplans(dev,::Type{Ta},::Type{Tb},::Type{Tc},layouts) where {Ta,Tb,Tc}
    Ta===Tb===Float16 && Tc in (Float16,Float32) && layouts==(:r,:k) &&
        supports_workgroup_bound(dev) && mapped_capability(dev) &&
        Shaders.supports_compiler_phase_boundary(dev) || return nothing
    plan=reference_plan(depth=32,group=2,stagger=0)
    (ExecutionChoice(plan,1;workgroup_bound=wgsize(plan_config(plan))),)
end

"Like a configuration, a bare plan is measured unsplit and with its heuristic split
count, under compiler defaults and, where supported, a bound matching its workgroup."
function plan_tuningchoices(plan,caps,M,N,K;workgroup_bound_supported=false)
    cfg=plan_config(plan)
    [ExecutionChoice(plan,splits;workgroup_bound=bound)
     for splits in unique((splitsfor(cfg,caps,M,N,K),1))
     for bound in (workgroup_bound_supported ? (nothing,wgsize(cfg)) : (nothing,))]
end

function operation_tuningchoices(available,dev,C,A,B,M,N,K)
    caps=Mantle.caps(dev);layouts=inputlayouts(A,B);guarded=guardedoutput(gemmstrides(C))
    bounds=supports_workgroup_bound(dev)
    choices=ExecutionChoice[]
    for entry in available
        pool=if entry isa GemmPlan
            plan_tuningchoices(entry,caps,M,N,K;workgroup_bound_supported=bounds)
        elseif is_plan_entry(entry)
            (entry,)
        else
            tuningchoices((entry,),caps,M,N,K,eltype(A),eltype(B);layouts,
                guarded_output=guarded,workgroup_bound_supported=bounds)
        end
        for choice in pool
            selected=prepare_execution(choice,dev,C,A,B,M,N,K)
            selected===nothing || push!(choices,selected)
        end
    end
    unique(choices)
end
