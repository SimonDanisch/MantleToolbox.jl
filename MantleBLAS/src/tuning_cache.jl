# Measured profiles own no arrays or devices. Mantle's concrete GPU devices are
# mutable identity objects, including their native context, and weak keys let
# retired/unreferenced devices disappear without recycling objectid entries.
struct MeasuredChoice{C<:ExecutionChoice}
    choice::C
    shared_bytes::Int
    workgroup_size::Int
end

struct TuningCache
    lock::ReentrantLock
    devices::WeakKeyDict{Mantle.Device,Dict{Any,MeasuredChoice}}
end
const TUNED = TuningCache(ReentrantLock(),WeakKeyDict{Mantle.Device,Dict{Any,MeasuredChoice}}())

"""
    clear_tuning!([device])

Remove installed measured GEMM choices, for one device or all devices. Ordinary
heuristic selection remains available. Clear after changing drivers, compiler
settings or kernel source in a live development session, then tune again.
Profiles are process-local and are never benchmarked or loaded implicitly.
"""
function clear_tuning!()
    lock(TUNED.lock) do
        empty!(TUNED.devices)
        empty!(PLAN_RANKED.devices)
    end
    nothing
end
function clear_tuning!(dev::Mantle.Device)
    lock(TUNED.lock) do
        delete!(TUNED.devices,dev)
        delete!(PLAN_RANKED.devices,dev)
    end
    nothing
end

defaultoperation(α,β,bias,epi) = Float32(α) == 1f0 && iszero(Float32(β)) &&
                                bias === nothing && epi === identity
capabilitykey(c) = (c.coopmat,c.tile,c.subgroup,c.coopmatsubgroup,c.sharedbudget,
                   c.workgrouplimit,c.cores,c.warps,Tuple(c.wggran),Tuple(c.shapes),Tuple(c.shape_ranges))
function operandkey(A)
    a = gemmstrides(A)
    (typeof(A),typeof(a[1]),eltype(A),a[2],a[3],a[4],min(16,Mantle.basealignment(a[1])),
     wideok(a,(a[3],a[4])),wideok(a,(a[4],a[3])))
end
function measuredkey(dev,C,A,B,M,N,K)
    (M,N,K,operandkey(C),operandkey(A),operandkey(B),guardedoutput(gemmstrides(C)),
     capabilitykey(Mantle.caps(dev)),Mantle.supports_workgroup_bound(dev),
     Mantle.address_index_type(dev),mapped_capability(dev),Shaders.supports_compiler_phase_boundary(dev))
end
function installchoice!(dev,C,A,B,M,N,K,choice::ExecutionChoice)
    Mantle.refuseretired(dev)
    validated=prepare_execution(choice,dev,C,A,B,M,N,K)
    validated===nothing && throw(ArgumentError("measured GEMM choice is no longer legal for this operation"))
    key = measuredkey(dev,C,A,B,M,N,K)
    measured = measured_entry(validated)
    lock(TUNED.lock) do
        entries = get!(() -> Dict{Any,MeasuredChoice}(),TUNED.devices,dev)
        entries[key] = measured
    end
    choice
end
function measuredchoice(dev,C,A,B,M,N,K)
    Mantle.retired(dev) && return nothing
    lock(TUNED.lock) do
        entries = get(TUNED.devices,dev,nothing)
        entries === nothing && return nothing
        isempty(entries) && return nothing
        key = measuredkey(dev,C,A,B,M,N,K)
        measured = get(entries,key,nothing)
        measured === nothing && return nothing
        # Full layout/type legality was checked on installation. The immutable
        # choice and exact operation/capability key preserve that proof; rebuilding
        # staging layouts here costs more than some small GEMMs. Only limits need
        # cheap checks. Source/compiler changes require clear_tuning!, as documented.
        caps = Mantle.caps(dev)
        choice = measured.choice
        bound = choice.workgroup_bound
        if !(measured.shared_bytes <= caps.sharedbudget && measured.workgroup_size <= caps.workgrouplimit &&
             (bound === nothing || (measured.workgroup_size <= bound <= caps.workgrouplimit && Mantle.supports_workgroup_bound(dev))))
            delete!(entries,key)
            return nothing
        end
        return choice
    end
end
