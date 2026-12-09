# Thread-value layouts and their partitions: CuTe's TiledCopy and TiledMMA. Everything
# here runs at generation time and yields the static layouts the lowering evaluates.

# ── copies ───────────────────────────────────────────────────────────────────

"""CuTe `TiledCopy`: one pass of the workgroup copies the elements `Tiler` selects of a
logical tile (per tile mode a layout, an integer `n` for `n:1`, or `:`), thread `t` its
values `TV(t, v)`, indices of the selection, column-major. The passes repeat over the
tile's remaining elements, the complement of `Tiler`."""
struct TiledCopy{Tiler,TV} end
copy_tiler(::TiledCopy{T}) where T = T
copy_tv(::TiledCopy{T,V}) where {T,V} = V

"""
    tiled_copy(tiler, threads, values[, thread_shape]) -> TiledCopy

CuTe's `make_tiled_copy` in thread-value form. `values` is one thread's block of the
selection; the blocks tile it in `values`' complement, and `threads` (CuTe's
`thr_layout`) maps a block's index in that grid to the thread that copies it. The thread
index factors as `thread_shape`, by default the grid's factors in thread order
(`thread_order_shape`); [`subgroup_shape`](@ref) factors it into lanes and
subgroups instead.
"""
function tiled_copy(tiler, threads::Layout, values::Layout, thread_shape=thread_order_shape(threads))
    blocks = composition(right_inverse(threads), Layout(thread_shape))   # thread -> block
    p = logical_product(values, blocks)
    TiledCopy{tiler,make_layout(layout_mode(p, 2), layout_mode(p, 1))}()
end

# The thread layout's mode sizes in increasing stride, the order thread indices walk them.
function thread_order_sizes(threads::Layout)
    f = flatten(threads)
    s, d = wrap_tuple(layout_shape(f)), wrap_tuple(layout_stride(f))
    Tuple(s[i] for i in sortperm(collect(d)) if s[i] > 1)
end
# The thread index factored by the block grid's modes in thread order.
thread_order_shape(threads::Layout) = unwrap_tuple(thread_order_sizes(threads))
"""The thread index factored as `(lanes, subgroups)` of `lanes` threads each, every factor
a piece of a block grid mode in thread order: how a subgroup's lanes and the subgroups
walk the grid."""
function subgroup_shape(threads::Layout, lanes::Integer)
    lane = (); groups = (); left = lanes
    for s in thread_order_sizes(threads)
        if left == 1
            groups = (groups..., s)
        elseif s <= left
            left % s == 0 || throw(ArgumentError("a grid mode does not divide the subgroup"))
            lane = (lane..., s); left ÷= s
        else
            s % left == 0 || throw(ArgumentError("a grid mode does not divide the subgroup"))
            lane = (lane..., left); groups = (groups..., s ÷ left); left = 1
        end
    end
    left == 1 || throw(ArgumentError("the threads do not fill whole subgroups"))
    isempty(groups) ? unwrap_tuple(lane) : (unwrap_tuple(lane), unwrap_tuple(groups))
end

# A rest mode without its size-one modes (dimensions one pass covers).
drop_unit_modes(l::Layout) = drop_unit_modes(layout_shape(l), l)
drop_unit_modes(shape, l::Layout) = l
function drop_unit_modes(s::Tuple, l::Layout)
    keep = Tuple(i for i in eachindex(s) if shape_size(s[i]) != 1)
    isempty(keep) && return Layout(1, 0)
    length(keep) == 1 ? layout_mode(l, only(keep)) : make_layout(map(i -> layout_mode(l, i), keep)...)
end

"""The (thread, value, repetition) ownership of a tiled copy over the logical tile
`shape` (column-major): CuTe's zipped divide of the tile by the tiler, its tile mode
composed with the TV layout, its rest mode, without size-one modes, the repetitions."""
function copy_ownership(copy::TiledCopy, shape::Tuple)
    z = zipped_divide(Layout(shape), copy_tiler(copy))
    tv = composition(layout_mode(z, 1), copy_tv(copy))
    LogicalMap(make_layout(layout_mode(tv, 1), layout_mode(tv, 2), drop_unit_modes(layout_mode(z, 2))), shape)
end

"""CuTe `partition_S`/`partition_D` of a static `tensor`, a layout over the copy's
logical tile: (thread, value, repetition) -> its offset. Where CuTe's divisibility fails
(passes that do not cover whole rows of blocks, `config_copy_ownership`), the same function
composed at run time: the tensor evaluated at the ownership's tile index."""
copy_partition(ownership::LogicalMap, tensor::Layout) =
    something(divisible_composition(tensor, ownership.layout), ComposedLayout(tensor, ownership.layout))
copy_partition(ownership::LogicalMap, tensor::ComposedLayout) =
    ComposedLayout(tensor.outer, copy_partition(ownership, tensor.inner))

# ── matrix operations ────────────────────────────────────────────────────────

operand_index(op) = op===:A ? 1 : op===:B ? 2 : throw(ArgumentError("operand must be :A or :B"))

"""A multiply instruction with its physical operand roles and its operand contract
([`OperandContract`](@ref)). `Transposed` computes C^T = B^T A^T: physical MatrixA holds
logical B, MatrixB logical A and the accumulator C^T. Physical fragment components stay the
backend's."""
struct MatrixAtom{Instruction,Transposed,Contract} end
MatrixAtom(instruction; transposed::Bool=false, contract::OperandContract=StridedOperands()) =
    MatrixAtom{instruction,transposed,contract}()
atom_instruction(::MatrixAtom{I}) where I = I
atom_transposed(::MatrixAtom{I,T}) where {I,T} = T
atom_contract(::MatrixAtom{I,T,C}) where {I,T,C} = C

"""Per logical operand, the logical atom coordinates ((m,k) for `:A`, (n,k) for `:B`,
(m,n) for `:C`) of a physical fragment's element (row, column), one layout each."""
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:A}) where {M,N,K,C} = (Layout((M,K),(1,0)), Layout((M,K),(0,1)))
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:B}) where {M,N,K,C} = (Layout((K,N),(0,1)), Layout((K,N),(1,0)))
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:C}) where {M,N,K,C} = (Layout((M,N),(1,0)), Layout((M,N),(0,1)))
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:A}) where {M,N,K,C} = (Layout((K,M),(0,1)), Layout((K,M),(1,0)))
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:B}) where {M,N,K,C} = (Layout((N,K),(1,0)), Layout((N,K),(0,1)))
fragment_coordinates(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:C}) where {M,N,K,C} = (Layout((N,M),(0,1)), Layout((N,M),(1,0)))

"""
    TiledMMA(atom; subgroups, atoms, permutation = (nothing, nothing))

CuTe's `TiledMMA`: the [`MatrixAtom`](@ref) `atom` repeated `atoms = (STM, STN, KA)`
times in each of `subgroups = (WM, WN)` subgroups. A tiled row index counts the atom's
row, then its repetitions, then the subgroups (column likewise); `permutation` maps tiled
rows and columns to the tile's (CuTe's PermutationMNK; `nothing` is the identity).
"""
struct TiledMMA{Atom,Subgroups,Atoms,Permutation} end
function TiledMMA(atom::MatrixAtom; subgroups::NTuple{2,Int}, atoms::NTuple{3,Int}, permutation=(nothing, nothing))
    mma = TiledMMA{atom,subgroups,atoms,permutation}()
    instruction = atom_instruction(atom)
    # Only mapped operands place a fragment's elements through a map; an opaque fragment
    # is the instruction's own block of the tile.
    (atom_transposed(atom) || permutation !== (nothing, nothing)) && !(atom_contract(atom) isa MappedOperands) &&
        throw(ArgumentError("a transposed or permuted tiled MMA needs mapped operands"))
    for (p, n) in zip(permutation, (atom_m(instruction) * atoms[1] * subgroups[1], atom_n(instruction) * atoms[2] * subgroups[2]))
        p === nothing || (layout_size(p) == n && sort(offsets_of(p)) == 0:n-1) ||
            throw(ArgumentError("a tiled MMA permutation must permute the tile's $n rows or columns"))
    end
    mma
end
offsets_of(l) = [l(i) for i in 0:layout_size(l)-1]
mma_atom(::TiledMMA{A}) where A = A
mma_params(::TiledMMA{A,S,R,P}) where {A,S,R,P} = (; atom=A, subgroups=S, atoms=R, permutation=P)
# Whether the tiled MMA loads its operands and stores its output through mapped memory
# operations: its atom's contract.
mapped(mma::TiledMMA) = atom_contract(mma_atom(mma)) isa MappedOperands

# A scalar stride over a (possibly nested) mode: compact strides of the mode, scaled.
spread_stride(s::Integer, d) = d
spread_stride(s::Tuple, d) = map(x -> x * d, first(compact_strides(s, 1)))
# The layout over a nested `domain` whose top-level modes advance by `strides`.
domain_layout(domain::Tuple, strides::Tuple) = Layout(domain, map(spread_stride, domain, strides))
permuted(::Nothing, l::Layout) = l
permuted(p::Layout, l::Layout) = composition(p, l)

"""
    partition_operand(mma, op[, domain]) -> (rows, k)

CuTe `partition_A` (`op = :A`) or `partition_B` (`:B`) in logical coordinates: the tile
row (m or n) and k of every element of a subgroup's operand fragments, as layouts over
the fragment coordinates (row, column, subgroup, fragment, phase); row and column are the
physical fragment's. `domain` refines the coordinates' shape ([`fragment_domain`](@ref)).
"""
function partition_operand(mma::TiledMMA, op::Symbol, domain=nothing)
    p = mma_params(mma); i = operand_index(op)
    rowmap, kmap = fragment_coordinates(p.atom, Val(op))
    r = (atom_m, atom_n)[i](atom_instruction(p.atom))
    natural = (layout_shape(rowmap)..., p.subgroups[i], p.atoms[i], p.atoms[3])
    rows = permuted(p.permutation[i], domain_layout(something(domain, natural), (layout_stride(rowmap)..., r * p.atoms[i], r, 0)))
    k = domain_layout(layout_shape(rows), (layout_stride(kmap)..., 0, 0, atom_k(atom_instruction(p.atom))))
    rows, k
end

# The factors a mode of the coordinate maps splits into against `memory`: each leaf as
# CuTe composes it with the memory mode of the coordinate it moves, at padding blocks of
# a padded memory too.
leaf_factors(memory::Layout, j, s, d) = flatten_tuple(layout_shape(composition(layout_mode(memory, j), Layout(s, d))))
function leaf_factors(memory::ComposedLayout{BlockPad{B,P},<:Layout}, j, s, d) where {B,P}
    c = composition(layout_mode(memory.inner, j), Layout(s, d))
    flatten_tuple(first(block_refinement(layout_shape(c), layout_stride(c), B)))
end
leaf_factors(memory, j, s, d) = (s,)
function refined_mode(s, strides, memory)
    leaves = flatten_tuple(s); factors = ()
    for (n, leaf) in enumerate(leaves)
        moved = findfirst(d -> flatten_tuple(d)[n] != 0, strides)
        factors = (factors..., (moved === nothing ? (leaf,) : leaf_factors(memory, moved, leaf, flatten_tuple(strides[moved])[n]))...)
    end
    unwrap_tuple(factors)
end
# The shape of operand maps over `memory`, each mode split where the memory splits it.
memory_refinement(maps::Tuple, memory) =
    map((s, i) -> refined_mode(s, map(m -> layout_stride(m)[i], maps), memory), layout_shape(first(maps)), Tuple(1:length(layout_shape(first(maps)))))

# The finest common refinement of two splittings of one mode: their factors merged at
# the union of their split points ((2,8) and (4,4) of 16 give (2,2,4)).
common_refinement(a::Integer, b::Integer) = a == b ? a : throw(ArgumentError("refined modes differ in size"))
function common_refinement(a, b)
    fa, fb = flatten_tuple(a), flatten_tuple(b)
    prod(fa) == prod(fb) || throw(ArgumentError("refined modes differ in size"))
    points = sort!(unique!([cumprod(collect(fa))[1:end-1]; cumprod(collect(fb))[1:end-1]]))
    bounds = [1; points; prod(fa)]
    all(i -> bounds[i+1] % bounds[i] == 0, 1:length(bounds)-1) ||
        throw(ArgumentError("splittings of a mode have no common refinement"))
    unwrap_tuple(Tuple(bounds[i+1] ÷ bounds[i] for i in 1:length(bounds)-1))
end

# The fragment coordinate domain both operands' maps share: each operand's partition
# refined by its memory layout, then their common refinement.
function fragment_domain(mma::TiledMMA, memory_a, memory_b)
    a = memory_refinement(partition_operand(mma, :A), memory_a)
    b = memory_refinement(partition_operand(mma, :B), memory_b)
    map(common_refinement, a, b)
end

"""
    operand_memory_layout(mma, op, memory_a, memory_b)

The physical memory map of operand `op`'s fragments: its shared layout (`memory_a` or
`memory_b`, over the operand's logical (row, k) tile) composed with the operand
partition over the common [`fragment_domain`](@ref).
"""
function operand_memory_layout(mma::TiledMMA, op::Symbol, memory_a, memory_b)
    domain = fragment_domain(mma, memory_a, memory_b)
    compose_coordinate_layout(op === :A ? memory_a : memory_b, partition_operand(mma, op, domain))
end

"""
    partition_output(mma) -> (m, n)

CuTe `partition_C` in logical coordinates: the tile row of every element of a
subgroup's accumulator fragments over (row subgroup, row, column, row fragment) and its
column over (column subgroup, row, column, column fragment), row and column the physical
fragment's.
"""
function partition_output(mma::TiledMMA)
    p = mma_params(mma); instruction = atom_instruction(p.atom)
    mmap, nmap = fragment_coordinates(p.atom, Val(:C))
    fragment = layout_shape(mmap)
    m = permuted(p.permutation[1], domain_layout((p.subgroups[1], fragment..., p.atoms[1]),
        (atom_m(instruction) * p.atoms[1], layout_stride(mmap)..., atom_m(instruction))))
    n = permuted(p.permutation[2], domain_layout((p.subgroups[2], fragment..., p.atoms[2]),
        (atom_n(instruction) * p.atoms[2], layout_stride(nmap)..., atom_n(instruction))))
    m, n
end

# `acc + l(c)` added term by term in mode order, leaf by leaf, without zero-stride terms.
@inline accumulate_offset(acc, c::Tuple, s::Tuple, d::Tuple) =
    length(c) == 1 ? accumulate_offset(acc, first(c), first(s), first(d)) :
    accumulate_offset(accumulate_offset(acc, first(c), first(s), first(d)), Base.tail(c), Base.tail(s), Base.tail(d))
@inline accumulate_offset(acc, c::Integer, s::Integer, d::Integer) = d == 0 ? acc : acc + c * oftype(c, d)
@inline function accumulate_offset(acc, c::Integer, s::Tuple, d::Tuple)
    n = oftype(c, shape_size(first(s)))
    acc = accumulate_offset(acc, rem(c, n), first(s), first(d))
    length(s) == 1 ? acc : accumulate_offset(acc, div(c, n), Base.tail(s), Base.tail(d))
end
@inline accumulate_offset(acc, l::Layout{S,D}, c) where {S,D} = accumulate_offset(acc, c, S, D)

# The (rows, columns, role) of the cooperative matrix a physical fragment of logical
# operand `op` (`:A`, `:B` or the accumulator `:C`) is.
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:A}) where {M,N,K,C} = (M, K, MatrixA)
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:B}) where {M,N,K,C} = (K, N, MatrixB)
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},false,C}, ::Val{:C}) where {M,N,K,C} = (M, N, Accumulator)
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:A}) where {M,N,K,C} = (K, M, MatrixB)
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:B}) where {M,N,K,C} = (N, K, MatrixA)
fragment_matrix(::MatrixAtom{Cooperative{M,N,K},true,C}, ::Val{:C}) where {M,N,K,C} = (N, M, Accumulator)
# The type expression of a physical fragment of `op` holding elements of type `T`.
fragment_type(mma::TiledMMA, op::Symbol, T) =
    (f = fragment_matrix(mma_atom(mma), Val(op)); :(AcceleratedMatrix{$T,$(f[1]),$(f[2]),$(f[3])}))
# The (row, column) subgroup coordinate expressions of subgroup `s`, column-major.
subgroup_coordinates(mma::TiledMMA, s, I) =
    (w = mma_params(mma).subgroups[1]; (:($s % $I($w)), :($s ÷ $I($w))))
# The update `c += a b` of logical fragments `a` and `b`, in the atom's physical operand order.
fragment_product(mma::TiledMMA, a, b, c) = atom_transposed(mma_atom(mma)) ? :(muladd($b, $a, $c)) : :(muladd($a, $b, $c))

# ── shared memory banks ──────────────────────────────────────────────────────

"""
    bank_conflicts(addresses, access_bytes; banks = 32, bank_bytes = 4) -> Int

How many ways the busiest bank serves when lanes access `access_bytes` each at byte
`addresses` (one per lane, in lane order): shared memory serves `banks*bank_bytes ÷
access_bytes` consecutive lanes per phase, and lanes of one phase touching the same word
share it. 1 is conflict-free.
"""
function bank_conflicts(addresses, access_bytes::Integer; banks::Integer=32, bank_bytes::Integer=4)
    worst = 1
    for phase in Iterators.partition(addresses, max(1, banks * bank_bytes ÷ access_bytes))
        words = Dict{Int,Set{Int}}()
        for a in phase, w in a ÷ bank_bytes:(a + access_bytes - 1) ÷ bank_bytes
            push!(get!(Set{Int}, words, mod(w, banks)), w)
        end
        worst = max(worst, maximum(length, values(words)))
    end
    worst
end

"""The swizzle of a tile whose rows hold `units` 16-byte units (a power of two) that keeps
each unit whole and gives 8 consecutive rows 8 different units at every column: the low
three bits of the unit index XORed with the row bits above them (CuTe's Swizzle<3,M,3>
of 128-byte rows, for any row length). `unit_elements` elements make a unit."""
function row_swizzle(units::Integer, unit_elements::Integer)
    ispow2(units) && ispow2(unit_elements) || throw(ArgumentError("row swizzles need power-of-two rows and units"))
    l = trailing_zeros(units)
    Swizzle(min(3, l), trailing_zeros(unit_elements), max(l, 3))
end

"""
    conflict_free_swizzle(rows, unit_elements, accesses) -> Union{Swizzle,Nothing}

The narrowest swizzle of the shared tile `rows` (a layout in elements, power-of-two
cosize) in whole units of `unit_elements` (CuTe `Swizzle{B, log2(unit), S}`, `B <= 3`)
under which every access of `accesses(memory)`, pairs of (byte addresses in lane order,
bytes per lane) for the swizzled tile `memory`, is free of bank conflicts; `nothing` if
none is.
"""
function conflict_free_swizzle(rows::Layout, unit_elements::Integer, accesses)
    m = trailing_zeros(unit_elements); bits = trailing_zeros(layout_cosize(rows))
    ispow2(layout_cosize(rows)) || throw(ArgumentError("a swizzled tile needs a power-of-two cosize"))
    for b in 1:3, s in b:bits-m-b
        memory = composition(Swizzle(b, m, s), rows)
        all(((addresses, bytes),) -> bank_conflicts(addresses, bytes) == 1, accesses(memory)) && return Swizzle(b, m, s)
    end
    nothing
end
