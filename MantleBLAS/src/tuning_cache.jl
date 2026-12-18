# Tuned choices are keyed by the device's facts and the operation, as Tensile's library
# logic keys rocBLAS's solutions by architecture and problem: every device with the same
# facts takes the same choice, and a table of them is stored with the package
# (`tuning/solutions.toml`). A choice is its plan's specification and split count,
# rebuilt for the operation and proved against its operands at every use.

"""A measured plan specification, its split count, and whether to specialize on the exact shape."""
struct TunedChoice
    spec::PlanSpec
    splits::Int
    static::Bool
end
TunedChoice(spec::PlanSpec, splits::Int) = TunedChoice(spec, splits, false)

const TuningOperation = Union{GemmOperation,BatchedGemmOperation,ConvOperation,PackedInt8Operation,BlockPackedOperation}
const TuningKey = Tuple{String,TuningOperation,DataType,Symbol}

"""The tuned choices, keyed by device facts ([`factskey`](@ref)) and operation: those
`tune(...; cache = true)` installed and those [`load_tuning!`](@ref) read, the package's
table when the package loads."""
struct TuningCache
    lock::ReentrantLock
    entries::Dict{TuningKey,TunedChoice}
end
const TUNED = TuningCache(ReentrantLock(), Dict{TuningKey,TunedChoice}())

"""
    clear_tuning!([device])

Remove the tuned choices, for one device's facts or all of them, including those read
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
    facts = factskey(dev)
    lock(TUNED.lock) do
        filter!(entry -> first(first(entry)) != facts, TUNED.entries)
    end
    nothing
end

function tuning_epilogue(bias, epi)
    B = bias === nothing ? Nothing : eltype(bias)
    activation = Mantle.activationkind(epi)
    (B === Nothing || (B isa DataType && B <: Number)) && activation !== :unknown || return nothing
    return (B, activation)
end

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

function factskey(dev::Mantle.Device)
    key = factskey(Mantle.caps(dev))
    width = Mantle.staged_matrix_gemm_width(dev)
    width == 0 && return key
    limit = Mantle.staged_matrix_gemm_limit(dev)
    staged = key * ";staged_matrix=" * string(width)
    return limit == width ? staged : staged * ";staged_matrix_workgroup=" * string(limit)
end

const STAGED_MATRIX_SCHEDULES = let path = joinpath(@__DIR__, "..", "tuning", "staged_matrices.toml")
    Base.include_dependency(path)
    TOML.parsefile(path)["schedule"]
end

staged_adapter_matches(dev, facts, row) =
    Mantle.devicename(dev) == row["adapter"] && facts.coopmatsubgroup == row["subgroup"] &&
    facts.sharedbudget == row["shared_bytes"]

"""Apply a measured schedule to the IREE tile derivation on a matching browser adapter."""
function tuned_staged_matrix_spec(dev, op::GemmOperation, facts)
    for row in STAGED_MATRIX_SCHEDULES
        staged_adapter_matches(dev, facts, row) || continue
        op.Tc in (Float16, Float32) || continue
        seeds = MMASeeds(1, row["tiles"], row["k_tiles"], 0)
        contract = SharedMatrixOperands()
        tile = strided_tile(op, facts; seeds, contract)
        tile === nothing && continue
        stages = (row["depth"], row["store_stage"], Symbol(row["order"]))
        spec = tile_spec(tile, contract, op, facts; stages)
        group = row["group"]
        for traversal in get(row, "traversal", ())
            op.Tc === element_type(traversal["output"]) || continue
            op.layouts == Tuple(Symbol.(traversal["layouts"])) || continue
            (op.M, op.N, op.K) in Tuple.(traversal["problems"]) || continue
            group = traversal["group"]
            break
        end
        spec = with_group(spec, group)
        fits(spec, facts) && return spec
    end
    return nothing
end

"""Look up a measured full-tile schedule for a product with a partial column tile."""
function tuned_column_peeling(dev, op::GemmOperation, facts)
    for row in STAGED_MATRIX_SCHEDULES
        staged_adapter_matches(dev, facts, row) || continue
        for peel in get(row, "column_peeling", ())
            op.Tc === element_type(peel["output"]) || continue
            op.layouts == Tuple(Symbol.(peel["layouts"])) || continue
            (op.M, op.N, op.K) in Tuple.(peel["problems"]) || continue
            get(peel, "subgroups", 1) * facts.coopmatsubgroup <= facts.workgrouplimit || continue
            return peel
        end
    end
    return nothing
end

"""The specification `plan` was derived from for `op` (its tile, contract, pipeline and
traversal with the operation's input layouts, padded or not), or `nothing` for a plan no
specification of `op` builds."""
function plan_spec(plan::GemmPlan, op)
    for padded in (true, false)
        spec = PlanSpec(plan_tile(plan), atom_contract(mma_atom(plan.matrix)), gemm_operation(op).layouts,
                        plan.pipeline, plan.traversal, padded)
        build(spec, op) === plan && return spec
    end
    nothing
end

function installchoice!(dev,C,A,B,choice::ExecutionChoice; bias=nothing, epi=identity)
    Mantle.refuseretired(dev)
    prepare_execution(choice,dev,C,A,B)===nothing && throw(ArgumentError("measured GEMM choice is no longer legal for this operation"))
    storechoice!(dev, GemmOperation(C,A,B), choice, bias, epi)
end
function installchoice!(dev, C, A::PackedInt8Weights, B, choice::ExecutionChoice; bias = nothing, epi = identity)
    Mantle.refuseretired(dev)
    prepare_execution(choice, dev, C, A, B) === nothing &&
        throw(ArgumentError("measured packed INT8 choice is no longer legal for this operation"))
    return storechoice!(dev, PackedInt8Operation(C, A, B), choice, bias, epi)
end
function installchoice!(dev, C, A::BlockPackedWeights, B, choice::ExecutionChoice; bias = nothing, epi = identity)
    Mantle.refuseretired(dev)
    prepare_execution(choice, dev, C, A, B) === nothing &&
        throw(ArgumentError("measured block-packed choice is no longer legal for this operation"))
    return storechoice!(dev, BlockPackedOperation(C, A, B), choice, bias, epi)
end
function installchoice!(dev, op::ConvOperation, out, x, w, choice::ExecutionChoice;
                        bias = nothing, epi = identity)
    Mantle.refuseretired(dev)
    prepare_execution(choice.config, choice.splits, dev, op, out, x, w) === nothing &&
        throw(ArgumentError("measured convolution choice is no longer legal for this operation"))
    storechoice!(dev, op, choice, bias, epi)
end
function storechoice!(dev, op, choice, bias, epi)
    epilogue = tuning_epilogue(bias, epi)
    epilogue === nothing && throw(ArgumentError("tuning cache requires a known bias type and activation"))
    spec = plan_spec(choice.config, op)
    spec === nothing && throw(ArgumentError("only a plan derived for this operation can be installed"))
    lock(TUNED.lock) do
        TUNED.entries[(factskey(dev), op, epilogue...)] = TunedChoice(spec, choice.splits)
    end
    choice
end
function measuredchoice(dev,C,A,B; bias=nothing, epi=identity)
    op = GemmOperation(C,A,B)
    tuned = storedchoice(dev, op, bias, epi)
    tuned === nothing && return nothing
    prepare_execution(build(tuned.spec, op), tuned.splits, dev, C, A, B)
end
function measuredchoice(dev, C, A::PackedInt8Weights, B; bias = nothing, epi = identity)
    op = PackedInt8Operation(C, A, B)
    tuned = storedchoice(dev, op, bias, epi)
    tuned === nothing && return nothing
    return prepare_execution(build(tuned.spec, op), tuned.splits, dev, C, A, B)
end
function measuredchoice(dev, C, A::BlockPackedWeights, B; bias = nothing, epi = identity)
    op = BlockPackedOperation(C, A, B)
    op === nothing && return nothing
    tuned = storedchoice(dev, op, bias, epi)
    tuned === nothing && return nothing
    plan = build(tuned.spec, op)
    plan === nothing && return nothing
    return prepare_execution(plan, tuned.splits, dev, C, A, B)
end
function selectexecution(dev, op::ConvOperation, out, x, w; bias = nothing, epi = identity)
    tuned = storedchoice(dev, op, bias, epi)
    if tuned !== nothing
        choice = prepare_execution(build(tuned.spec, op), tuned.splits, dev, op, out, x, w)
        choice === nothing || return choice
    end
    derivedexecution(dev, op, (op, out, x, w))
end
function storedchoice(dev, op, bias, epi)
    Mantle.retired(dev) && return nothing
    epilogue = tuning_epilogue(bias, epi)
    epilogue === nothing && return nothing
    key = (factskey(dev), op, epilogue...)
    lock(() -> get(TUNED.entries, key, nothing), TUNED.lock)
end

# ── stored tables ─────────────────────────────────────────────────────────────

"""
    save_tuning(path)

Write the tuned choices to the TOML table `path`, one entry per device facts and operation
with its plan's specification: the table [`load_tuning!`](@ref) reads. The package's own
table, `tuning/solutions.toml`, is read when the package loads.
"""
function save_tuning(path)
    function order(((facts, op, bias_type, activation), _))
        g = gemm_operation(op)
        (facts, g.M, g.N, g.K, string(op), string(bias_type), activation)
    end
    entries = lock(() -> sort!(collect(TUNED.entries); by = order), TUNED.lock)
    rows = map(entries) do ((facts, op, bias_type, activation), tuned)
        s = spec_params(tuned.spec)
        g = gemm_operation(op)
        row = Dict{String,Any}("facts" => facts, "M" => g.M, "N" => g.N, "K" => g.K,
            "types" => string.([g.Ta, g.Tb, g.Tc]), "layouts" => string.(collect(g.layouts)),
            "guarded_output" => g.guarded_output, "splits" => tuned.splits, s...)
        if op isa ConvOperation
            geometry = im2col_params(op.source)
            row["convolution"] = Dict("input" => collect(op.input), "images" => op.images,
                (string(key) => collect(value) for (key, value) in pairs(geometry))...)
        elseif op isa PackedInt8Operation
            row["packed_int8"] = true
            packed_scale_after(op) && (row["scale_after"] = true)
        elseif op isa BlockPackedOperation
            row["block_packed"] = string(op.format)
            row["block_keys"] = collect(op.keys)
        elseif op isa BatchedGemmOperation
            row["batch_count"] = op.count
        end
        tuned.static && (row["static"] = true)
        bias_type === Nothing || (row["bias_type"] = string(bias_type))
        activation === :identity || (row["activation"] = string(activation))
        row
    end
    open(io -> TOML.print(io, Dict("choice" => rows); sorted = true), path, "w")
    path
end

const TUNING_SOLUTIONS = joinpath(@__DIR__, "..", "tuning", "solutions.toml")
Base.include_dependency(TUNING_SOLUTIONS)

"""
    load_tuning!(path = the package's table)

Add the choices of the TOML table `path` ([`save_tuning`](@ref)) to the tuned choices.
"""
function load_tuning!(path = TUNING_SOLUTIONS)
    table = TOML.parsefile(path)
    rows = get(table, "choice", Any[])
    loaded = map(rows) do row
        op = GemmOperation(row["M"], row["N"], row["K"], map(element_type, row["types"])...,
                           Tuple(Symbol.(row["layouts"])), row["guarded_output"])
        if haskey(row, "convolution")
            c = row["convolution"]
            src = Im2col(Tuple(c["filter"]), Tuple(c["stride"]), Tuple(c["padding"]),
                         Tuple(c["dilation"]), Tuple(c["order"]))
            op = ConvOperation(op, src, Tuple(c["input"]), c["images"])
        elseif get(row, "packed_int8", false)
            op = PackedInt8Operation{get(row, "scale_after", false)}(op)
        elseif haskey(row, "block_packed")
            op = BlockPackedOperation(op, Tuple(row["block_keys"]), Symbol(row["block_packed"]))
        elseif haskey(row, "batch_count")
            op = BatchedGemmOperation(op, row["batch_count"])
        end
        bias_type = haskey(row, "bias_type") ? element_type(row["bias_type"]) : Nothing
        activation = Symbol(get(row, "activation", "identity"))
        (row["facts"], op, bias_type, activation) => TunedChoice(row_spec(row), row["splits"], get(row, "static", false))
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
    contracts = (StridedOperands = StridedOperands(), MappedOperands = MappedOperands(),
                 ScalarOperands = ScalarOperands(), SharedMatrixOperands = SharedMatrixOperands())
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

const TUNED_GEMV_SCHEDULES = let
    path = joinpath(@__DIR__, "..", "tuning", "gemv.toml")
    Base.include_dependency(path)
    rows = get(TOML.parsefile(path), "device", ())
    plans = Dict{Tuple{Int,Int,DataType},Vector{Pair{String,LocalGemv}}}()
    for row in rows, shape in row["shape"]
        key = (shape["M"], shape["K"], element_type(shape["element"]))
        policy = LocalGemv{shape["policy"]...}()
        push!(get!(plans, key, Pair{String,LocalGemv}[]), row["facts"] => policy)
    end
    plans
end

function tuned_local_gemv(dev, M, K, T)
    schedules = get(TUNED_GEMV_SCHEDULES, (M, K, T), nothing)
    schedules === nothing && return nothing
    key = factskey(dev)
    for (facts, policy) in schedules
        facts == key && return policy
    end
    return nothing
end
