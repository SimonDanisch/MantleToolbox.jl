# Tuned choices are keyed by the device's facts and the operation, as Tensile's library
# logic keys rocBLAS's solutions by architecture and problem: every device with the same
# facts takes the same choice, and a table of them is stored with the package
# (`tuning/solutions.toml`). A choice is its plan's specification and split count,
# rebuilt for the operation and proved against its operands at every use.

"""A tuned choice: the specification of its plan ([`PlanSpec`](@ref)) and its split count."""
struct TunedChoice
    spec::PlanSpec
    splits::Int
end

"""The tuned choices, keyed by device facts ([`factskey`](@ref)) and operation: those
`tune(...; cache = true)` installed and those [`load_tuning!`](@ref) read, the package's
table when the package loads."""
struct TuningCache
    lock::ReentrantLock
    entries::Dict{Tuple{String,GemmOperation},TunedChoice}
end
const TUNED = TuningCache(ReentrantLock(), Dict{Tuple{String,GemmOperation},TunedChoice}())

"""
    clear_tuning!([device])

Remove the tuned GEMM choices, for one device's facts or all of them, including those read
from the package's table ([`load_tuning!`](@ref) reads it again). Ordinary derived
selection remains available. Clear after changing drivers, compiler settings or kernel
source in a live development session, then tune again.
"""
function clear_tuning!()
    lock(TUNED.lock) do
        empty!(TUNED.entries)
    end
    nothing
end
function clear_tuning!(dev::Mantle.Device)
    facts = factskey(Mantle.caps(dev))
    lock(TUNED.lock) do
        filter!(entry -> first(first(entry)) != facts, TUNED.entries)
    end
    nothing
end

defaultoperation(α,β,bias,epi) = Float32(α) == 1f0 && iszero(Float32(β)) &&
                                bias === nothing && epi === identity

"""The device facts a tuned choice holds for, as text: every field of `Mantle.caps(dev)`,
matrix shapes by their element types, extents and scope."""
function factskey(c)
    io = IOBuffer(; sizehint = 1024)
    shape(s) = print(io, nameof(s.ab), '*', nameof(s.acc), '=', s.M, 'x', s.N, 'x', s.K, '@', nameof(typeof(s.scope)))
    print(io, c.coopmat, ';', c.tile, ';', c.subgroup, ';', c.coopmatsubgroup, ';', c.sharedbudget, ';',
          c.workgrouplimit, ';', c.cores, ';', c.warps, ';')
    for g in c.wggran
        print(io, g[1], 'x', g[2], 'x', g[3], 'x', g[4], ',')
    end
    print(io, ';')
    for s in c.shapes
        shape(s); print(io, ',')
    end
    print(io, ';')
    for r in c.shape_ranges
        shape(r.granularity); print(io, "<=", r.max_dimension, ',')
    end
    print(io, ';', c.mapped_matrix, ';', c.scheduling_barrier, ';', c.buffer_loads, ';', nameof(c.address_index))
    String(take!(io))
end

"""The specification `plan` was derived from for `op` (its tile, contract, pipeline and
traversal with the operation's input layouts, padded or not), or `nothing` for a plan no
specification of `op` builds."""
function plan_spec(plan::GemmPlan, op::GemmOperation)
    for padded in (true, false)
        spec = PlanSpec(plan_tile(plan), atom_contract(mma_atom(plan.matrix)), op.layouts, plan.pipeline, plan.traversal, padded)
        build(spec, op) === plan && return spec
    end
    nothing
end

function installchoice!(dev,C,A,B,choice::ExecutionChoice)
    Mantle.refuseretired(dev)
    prepare_execution(choice,dev,C,A,B)===nothing && throw(ArgumentError("measured GEMM choice is no longer legal for this operation"))
    op = GemmOperation(C,A,B)
    spec = plan_spec(choice.config, op)
    spec === nothing && throw(ArgumentError("only a plan derived for this operation can be installed"))
    lock(TUNED.lock) do
        TUNED.entries[(factskey(Mantle.caps(dev)), op)] = TunedChoice(spec, choice.splits)
    end
    choice
end
function measuredchoice(dev,C,A,B)
    Mantle.retired(dev) && return nothing
    op = GemmOperation(C,A,B)
    tuned = lock(() -> get(TUNED.entries, (factskey(Mantle.caps(dev)), op), nothing), TUNED.lock)
    tuned === nothing && return nothing
    prepare_execution(build(tuned.spec, op), tuned.splits, dev, C, A, B)
end

# ── stored tables ─────────────────────────────────────────────────────────────

"""
    save_tuning(path)

Write the tuned choices to the TOML table `path`, one entry per device facts and operation
with its plan's specification: the table [`load_tuning!`](@ref) reads. The package's own
table, `tuning/solutions.toml`, is read when the package loads.
"""
function save_tuning(path)
    entries = lock(() -> sort!(collect(TUNED.entries); by = e -> (e[1][1], e[1][2].M, e[1][2].N, e[1][2].K, string(e[1][2]))), TUNED.lock)
    rows = map(entries) do ((facts, op), tuned)
        s = spec_params(tuned.spec)
        Dict{String,Any}("facts" => facts, "M" => op.M, "N" => op.N, "K" => op.K,
            "types" => string.([op.Ta, op.Tb, op.Tc]), "layouts" => string.(collect(op.layouts)),
            "guarded_output" => op.guarded_output, "splits" => tuned.splits, s...)
    end
    open(io -> TOML.print(io, Dict("choice" => rows); sorted = true), path, "w")
    path
end

"""
    load_tuning!(path = the package's table)

Add the choices of the TOML table `path` ([`save_tuning`](@ref)) to the tuned choices.
"""
function load_tuning!(path = joinpath(pkgdir(@__MODULE__), "tuning", "solutions.toml"))
    table = TOML.parsefile(path)
    rows = get(table, "choice", Any[])
    loaded = map(rows) do row
        op = GemmOperation(row["M"], row["N"], row["K"], map(element_type, row["types"])...,
                           Tuple(Symbol.(row["layouts"])), row["guarded_output"])
        (row["facts"], op) => TunedChoice(row_spec(row), row["splits"])
    end
    lock(TUNED.lock) do
        foreach(((key, tuned),) -> TUNED.entries[key] = tuned, loaded)
    end
    length(loaded)
end

# A specification as table fields and back: the atom by its kind and parameters, every
# other part by its parameters.
function spec_params(spec::PlanSpec)
    p = params(spec.tile); q = pipeline_params(spec.pipeline); r = traversal_params(spec.traversal)
    Dict{String,Any}("atom" => string(nameof(p.AT)), "atom_params" => collect(p.AT.parameters),
        "tile" => [p.STM, p.STN, p.WM, p.WN, p.KA, p.L], "exact" => p.EXACT, "index" => string(p.I),
        "contract" => string(nameof(typeof(spec.contract))), "spec_layouts" => string.(collect(spec.layouts)),
        "pipeline" => [q.depth, q.store_stage, q.phases, q.operand_slots], "order" => string(pipeline_order(spec.pipeline)),
        "padded" => spec.padded,
        "traversal" => [r.group, r.stagger, r.stagger_stride])
end
function row_spec(row)
    atoms = (Cooperative = Cooperative, OuterProduct = OuterProduct)
    contracts = (StridedOperands = StridedOperands(), MappedOperands = MappedOperands(), ScalarOperands = ScalarOperands())
    AT = getfield(atoms, Symbol(row["atom"])){row["atom_params"]...}
    tile = GemmTile{AT, row["tile"]..., row["exact"], element_type(row["index"])}
    depth, store_stage, phases, operand_slots = row["pipeline"]
    group, stagger, stagger_stride = row["traversal"]
    PlanSpec(tile, getfield(contracts, Symbol(row["contract"])), Tuple(Symbol.(row["spec_layouts"])),
             PipelinePlan(; depth, store_stage, phases, operand_slots, order=Symbol(row["order"])),
             TraversalPlan(; group, stagger, stagger_stride), row["padded"])
end
function element_type(name::AbstractString)
    T = getfield(Base, Symbol(name))
    T isa DataType && T <: Number || throw(ArgumentError("$name is no element type"))
    T
end
