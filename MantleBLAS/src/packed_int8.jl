# Mixed-input GEMM, as in CUTLASS's mixed-input collective. The copy of the
# narrow operand unpacks and applies its scales before the matrix instruction.
# The rest of the plan uses the existing FP16 tile, pipeline and epilogue.

"""
    PackedInt8Weights(words, scales, rows; scale_after = false)

A logical Float16 matrix of `rows` output channels. Each UInt32 in `words`
holds four signed INT8 weights in consecutive rows, low byte first, and
`scales` holds one Float32 multiplier per row. The load rounds the scaled
weight to Float16 before the multiply. With `scale_after = true`, the multiply
uses the unscaled INT8 values converted exactly to Float16 and scales each
row of the FP32 accumulator before the output epilogue. This mode requires
whole row tiles and an unsplit plan with native strided matrix loads.
"""
struct PackedInt8Weights{W,S,LateScale}
    words::W
    scales::S
    rows::Int
    function PackedInt8Weights(words::W, scales::S, rows::Integer; scale_after::Bool = false) where {W,S}
        rows >= 0 && ndims(words) == 2 && size(words, 1) == cld(rows, 4) &&
            size(scales) == (rows,) || throw(DimensionMismatch("invalid packed INT8 weight or row scale shape"))
        eltype(words) === UInt32 && eltype(scales) === Float32 ||
            throw(ArgumentError("packed INT8 weights require UInt32 words and Float32 scales"))
        return new{W,S,scale_after}(words, scales, Int(rows))
    end
end
Base.size(a::PackedInt8Weights) = (a.rows, size(a.words, 2))
Base.size(a::PackedInt8Weights, i::Integer) = i == 1 ? a.rows : size(a.words, i)
Base.eltype(::PackedInt8Weights) = Float16
gemvok(::PackedInt8Weights) = false

struct PackedInt8Source{LateScale} end
source_names(::PackedInt8Source) = (:weight_scales, :scale_offset, :scale_stride)
source_matches(::PackedInt8Source, op, shape) = op === :A
operand_element_type(::PackedInt8Source, storage) = Float16

@inline packed_int8_value(word::UInt32, lane) = reinterpret(Int8, (word >> (8 * lane)) % UInt8)

packed_row_name(t, rep, v) = Symbol(:packed_row_, t.tag, key_name(copy_row_key(t, rep, v)))
packed_scale_name(t, rep, v) = Symbol(:packed_scale_, t.tag, key_name(copy_row_key(t, rep, v)))

function source_setup(::PackedInt8Source{LateScale}, access, t) where {LateScale}
    I = t.I; AI = t.AI
    block = Expr(:block)
    seen = Set{Any}()
    for rep in 0:t.repetitions-1, v in 0:(LateScale ? 4 : 1):t.V-1
        key = copy_row_key(t, rep, v)
        key in seen && continue
        push!(seen, key)
        r = packed_row_name(t, rep, v)
        coord = key isa Integer ? :($(t.row(0, 0)) + $I($key)) : t.row(v, rep)
        push!(block.args, :($r = tm + $coord))
        LateScale && continue
        s = packed_scale_name(t, rep, v)
        # A guarded kernel also sets up its interior copy before checking the
        # output tile. Clamp only these scale reads, whose excess rows are discarded.
        index = isexact(t.tile) ? r : :(min($r, M - $I(1)))
        push!(block.args, :($s = @inbounds weight_scales[$AI(scale_offset) + $AI($index) * $AI(scale_stride)]))
    end
    return block
end

function source_fetch!(::PackedInt8Source{LateScale}, setup, t, rep) where {LateScale}
    (; I, AI, chunk, W, access) = t
    k = Symbol(:packed_k_, t.tag, rep)
    body = Expr(:block, :($k = kf + $(t.kk(0, rep))))
    for w in 0:W-1
        decode = Expr(:block)
        elements = Expr[]
        for j in 0:chunk÷4-1
            v = w * chunk + 4j
            r = packed_row_name(t, rep, v)
            word = Symbol(:packed_word_, t.tag, rep, :_, v)
            read = :(@inbounds A[$AI(ao) + $AI($r >> $I(2)) * $AI(ar) + $AI($k) * $AI(ac)])
            push!(decode.args, :($word = $(access isa Interior ? read : :($r < M ? $read : UInt32(0)))))
            for lane in 0:3
                weight = :(packed_int8_value($word, $lane))
                push!(elements, LateScale ? :(Float16($weight)) :
                      :(Float16(Float32($weight) * $(packed_scale_name(t, rep, v + lane)))))
            end
        end
        dst = t.fetched(rep, w * chunk)
        push!(decode.args, packed_chunk(elements))
        value = access isa Residue ? :($k < K ? $decode : $(packed_chunk(fill(:(Float16(0)), chunk)))) : decode
        push!(body.args, :($dst = $value))
    end
    return body
end

"Apply a broadcast of each row's scale to the completed FP32 fragments."
function source_epilogue(::PackedInt8Source{true}, plan, AI)
    p = params(plan_tile(plan)); I = p.I
    m, n = atom_m(p.AT), atom_n(p.AT)
    return nexp(p.STM, :i, quote
        scale_fragment_i = AcceleratedMatrix{Float32,$m,$n,Accumulator}(
            pointer(weight_scales), $AI(scale_offset) + $AI(tm + am + $I((i - 1) * $m)), $I(0), Val(false))
        $(nexp(p.STN, :j, :(c_i_j = Mantle.coopmat_mul(c_i_j, scale_fragment_i))))
    end)
end
struct PackedInt8Operation{LateScale}
    gemm::GemmOperation
end
gemm_operation(op::PackedInt8Operation) = op.gemm
packed_scale_after(::PackedInt8Weights{W,S,LateScale}) where {W,S,LateScale} = LateScale
packed_scale_after(::Union{PackedInt8Source{LateScale},PackedInt8Operation{LateScale}}) where {LateScale} = LateScale

function PackedInt8Operation(C, A::PackedInt8Weights, B; β = 0f0)
    m, n, k = checkdims(C, A, B)
    b = gemmstrides(B); c = gemmstrides(C)
    (b === nothing || c === nothing) && throw(UnsupportedPlan("packed INT8 GEMM requires strided activation and output"))
    layout_b = contiguous(b[4], b[3])
    return PackedInt8Operation{packed_scale_after(A)}(GemmOperation(m, n, k, Float16, eltype(B), eltype(C),
        (:r, layout_b === :none ? :k : layout_b), guardedoutput(c, β)))
end

build(spec::PlanSpec, op::PackedInt8Operation{LateScale}) where {LateScale} =
    with_a_source(Val(build(spec, op.gemm)), Val(PackedInt8Source{LateScale}()))

@generated function packed_copy_legal(::Val{Copy}) where Copy
    meta = copy_access_metadata(Copy)
    return :( $(copy_width(Copy) % 4 == 0 && meta.direction === :r && meta.gr % 4 == 0) )
end

function packed_int8_specs(dev, op::PackedInt8Operation; alternatives = false)
    facts = Mantle.caps(dev)
    staged = staged_matrix_facts(dev, facts)
    if staged !== nothing
        return staged_matrix_specs(op.gemm, staged; alternatives)
    end
    return plan_specs(op.gemm, Mantle.DeviceCaps(facts; mapped_matrix = false);
                      alternatives, matrix_only = true)
end

function prepare_execution(plan::GemmPlan, splits, dev, C, A::PackedInt8Weights, B; β = 0f0)
    source = plan.copy_a.source
    source isa PackedInt8Source && packed_scale_after(source) == packed_scale_after(A) &&
        packed_copy_legal(Val(plan.copy_a)) || return nothing
    tile = plan_tile(plan)
    atomof(tile) <: Cooperative || return nothing
    a = gemmstrides(A.words); b = gemmstrides(B); c = gemmstrides(C); s = gemmstrides(A.scales)
    any(isnothing, (a, b, c, s)) && return nothing
    m, n, k = checkdims(C, A, B)
    facts = plan_facts(dev, plan)
    AI = facts.address_index
    if packed_scale_after(A)
        # A zero-stride scale fragment reads whole aligned groups of rows.
        splits == 1 && m % bm(tile) == 0 && atom_contract(mma_atom(plan.matrix)) isa StridedOperands &&
            s[3] == 1 && (s[2] - 1) % 4 == 0 && Mantle.basealignment(s[1]) >= 16 || return nothing
    end
    plan_address_legal(AI, size(A.words), a[2], a[3:4], sizeof(UInt32)) || return nothing
    plan_address_legal(AI, (m,), s[2], (s[3],), sizeof(Float32)) || return nothing
    I = params(plan_tile(plan)).I
    max(s[2], s[3]) <= typemax(I) || return nothing
    operand_refusal(plan, c, a, b, (m, n, k), splits, facts, β) === nothing || return nothing
    vb, ub = plan_copy_access(plan.copy_b, b, (b[4], b[3]), (n, k), eltype(B))
    proof = prepared_plan(Val(plan), Val(false), plan_flag(vb), Val(false), plan_flag(ub), AI)
    return ExecutionChoice{typeof(plan),typeof(proof)}(plan, splits, proof)
end

function derived_packed_int8(dev, op, C, A, B; β)
    for alternatives in (false, true), spec in packed_int8_specs(dev, op; alternatives)
        plan = build(spec, op)
        g = op.gemm
        for splits in unique((splitsfor(plan, plan_facts(dev, plan), g.M, g.N, g.K), 1))
            choice = prepare_execution(plan, splits, dev, C, A, B; β)
            choice === nothing || return choice
        end
    end
    return nothing
end

function derivedexecution(dev, C, A::PackedInt8Weights, B; β = 0f0)
    op = PackedInt8Operation(C, A, B; β)
    choice = derived_packed_int8(dev, op, C, A, B; β)
    choice === nothing && throw(UnsupportedPlan("no generated packed INT8 plan for this product"))
    return choice
end

function gemm_launches(choice::ExecutionChoice, C, A::PackedInt8Weights, B;
                       device = Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])),
                       kwargs...)
    c, a, b, s = map(gemmstrides, (C, A.words, B, A.scales))
    I = params(plan_tile(choice.config)).I
    source = (s[1], I(s[2]), I(s[3]))
    product(; kw...) = launch(execution_recipe(choice), c, a, b, checkdims(C, A, B), source; device, kw...)
    return product_launches(product, c, C, choice.splits, size(C); kwargs...)
end
