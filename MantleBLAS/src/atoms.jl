# ── atoms ─────────────────────────────────────────────────────────────────────
#
# A multiply atom is the instruction one subgroup issues, plus its operand contract: how
# its operands reach registers from shared memory. The derivation (derive.jl) reads the
# contract from the device facts and the shared layouts from the contract.

abstract type Atom end

"""Scalar outer products over an `LM x LN` lane grid, one subgroup of `LM*LN` lanes. Each
lane owns `TM` contiguous rows and `TN` contiguous columns, read as shared vectors along M
and N, and each multiply advances K by one (CUTLASS's SIMT mainloops, MN-major shared
tiles: sm100_simt_builder.inl). Register extents are multiples of four for whole shared
vectors."""
struct OuterProduct{TM,TN,LM,LN} <: Atom end

"""A subgroup matrix instruction with M x N x K shape, fp16 inputs and fp32 accumulation.
The device's facts list the shape (`DeviceCaps.shapes`, `shape_ranges`)."""
struct Cooperative{M,N,K} <: Atom end
const Coop = Cooperative{16,16,16}

atom_m(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM * TM
atom_n(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LN * TN
atom_k(::Type{<:OuterProduct}) = 1
lane_rows(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM
"The lanes an outer product spans: its lane grid."
atom_lanes(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM * LN

atom_m(::Type{Cooperative{M,N,K}}) where {M,N,K} = M
atom_n(::Type{Cooperative{M,N,K}}) where {M,N,K} = N
atom_k(::Type{Cooperative{M,N,K}}) where {M,N,K} = K

"The element type an atom's operands are staged in shared memory as."
stagingtype(::Type{<:OuterProduct}) = Float32
stagingtype(::Type{<:Cooperative}) = Float16

scalartype(::Type{NTuple{4,VecElement{T}}}) where {T} = T

# ── operand contracts ────────────────────────────────────────────────────────

"""How an atom's operands reach registers from shared memory, which decides the shared
layouts a plan may choose (layout derivation, derive.jl)."""
abstract type OperandContract end

"""Opaque fragments: VK_KHR_cooperative_matrix, Metal's simdgroup matrices, WebGPU's
subgroup matrices. A fragment loads and stores only as one row- or column-major block with
one stride, a multiple of 16 bytes (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986), and
the backend owns its register layout. A shared tile is affine: a contiguous minor dimension
and one padded stride, no swizzle."""
struct StridedOperands <: OperandContract end

"""Opaque subgroup matrix fragments whose loads and stores require workgroup memory."""
struct SharedMatrixOperands <: OperandContract end
const AffineMatrixOperands = Union{StridedOperands,SharedMatrixOperands}

"""A known register layout: the backend's mapped loads (`Shaders.coopmat_load_mapped`) place
every element of a fragment through a logical coordinate map, so a shared tile may follow
the register layout (Tensile's WMMA layouts on ROCm, CUDA's mma.sync fragments). The device
fact `mapped_matrix` says where."""
struct MappedOperands <: OperandContract end

"""Scalar register tiles: each lane reads shared vectors along M and N."""
struct ScalarOperands <: OperandContract end

"The contract of a device's matrix atoms: mapped where the facts know the register layout."
matrix_contract(facts) = facts.mapped_matrix ? MappedOperands() : StridedOperands()
