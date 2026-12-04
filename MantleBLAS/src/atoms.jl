# ── atoms ─────────────────────────────────────────────────────────────────────

abstract type Atom end

"""Scalar FMA: 64 lanes as 8 x 8, lane (r, c) holding rows `r + 8t` and columns
`TN*c + u` of an (8TM) x (8TN) block; k in steps of 4, one shared vector."""
struct FMA{TM,TN} <: Atom end

"""Cooperative matrix 16 x 16 x 16, fp16 operands, fp32 accumulators, 32 lanes."""
struct Coop <: Atom end

atom_m(::Type{FMA{TM,TN}}) where {TM,TN} = 8TM
atom_n(::Type{FMA{TM,TN}}) where {TM,TN} = 8TN
atom_k(::Type{<:FMA}) = 4
lanes(::Type{<:FMA}) = 64
smemtype(::Type{<:FMA}) = V4f
# The dimension a shared vector runs along, per operand: :k, or :r (m for A, n for B).
vecdim(::Type{<:FMA}, ::Val) = :k

atom_m(::Type{Coop}) = 16
atom_n(::Type{Coop}) = 16
atom_k(::Type{Coop}) = 16
lanes(::Type{Coop}) = 32
smemtype(::Type{Coop}) = V4h
vecdim(::Type{Coop}, ::Val{:A}) = :r   # a column-major A fragment: m contiguous
vecdim(::Type{Coop}, ::Val{:B}) = :k   # a column-major B fragment: k contiguous

scalartype(::Type{NTuple{4,VecElement{T}}}) where {T} = T
