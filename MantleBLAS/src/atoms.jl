# ── atoms ─────────────────────────────────────────────────────────────────────

abstract type Atom end
abstract type RegisterTile{TM,TN} <: Atom end

"""Scalar FMA: 64 lanes as 8 x 8, lane (r, c) holding rows `r + 8t` and columns
`TN*c + u` of an (8TM) x (8TN) block; k in steps of 4, one shared vector."""
struct FMA{TM,TN} <: RegisterTile{TM,TN} end

"""Scalar outer products over an LM x LN lane grid. Each lane owns TM contiguous
rows and TN contiguous columns. Shared vectors run along M and N, and each multiply
advances K by one. Register extents are multiples of four for whole shared vectors."""
struct OuterProduct{TM,TN,LM,LN} <: RegisterTile{TM,TN} end
const OuterFMA{TM,TN} = OuterProduct{TM,TN,8,8}

"""A subgroup matrix instruction with M x N x K shape, fp16 inputs and fp32 accumulation.
The host must find this shape in the device's matrix capability table."""
struct Cooperative{M,N,K} <: Atom end
const Coop = Cooperative{16,16,16}

atom_m(::Type{<:RegisterTile{TM,TN}}) where {TM,TN} = 8TM
atom_n(::Type{<:RegisterTile{TM,TN}}) where {TM,TN} = 8TN
atom_k(::Type{<:FMA}) = 4
atom_k(::Type{<:OuterProduct}) = 1
lanes(::Type{<:RegisterTile}) = 64
lane_rows(::Type{<:RegisterTile}) = 8
atom_m(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM * TM
atom_n(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LN * TN
lanes(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM * LN
lane_rows(::Type{OuterProduct{TM,TN,LM,LN}}) where {TM,TN,LM,LN} = LM
smemtype(::Type{<:RegisterTile}) = V4f
# The dimension a shared vector runs along, per operand: :k, or :r (m for A, n for B).
vecdim(::Type{<:FMA}, ::Val) = :k
vecdim(::Type{<:OuterProduct}, ::Val) = :r

atom_m(::Type{Cooperative{M,N,K}}) where {M,N,K} = M
atom_n(::Type{Cooperative{M,N,K}}) where {M,N,K} = N
atom_k(::Type{Cooperative{M,N,K}}) where {M,N,K} = K
lanes(::Type{<:Cooperative}) = 32
smemtype(::Type{<:Cooperative}) = V4h
vecdim(::Type{<:Cooperative}, ::Val{:A}) = :r   # a column-major A fragment: m contiguous
vecdim(::Type{<:Cooperative}, ::Val{:B}) = :k   # a column-major B fragment: k contiguous

scalartype(::Type{NTuple{4,VecElement{T}}}) where {T} = T
