# ── configuration ────────────────────────────────────────────────────────────

"""Explicit staging policy: shared-buffer count, packed 16-byte matrix vectors,
and register prefetch for an exact loop. Every policy lowers from its pipeline schedule
([`pipeline_schedule`](@ref)): with prefetch through one buffer, or a ring of `Buffers` that
copies the tile `Buffers-1` ahead; without it one buffer copies each tile before multiplying
it, and two buffers store each tile a step after fetching it.
Integer buffer counts in `Config` retain the default policy for that instruction and tile."""
struct Pipeline{Buffers,Packed,Prefetch} end
"A staging policy with explicit contiguous dimensions for shared A and B tiles."
struct OperandLayouts{Policy,A,B} end
stagebuffers(n::Integer) = n
stagebuffers(::Type{Pipeline{B,P,F}}) where {B,P,F} = B
stagebuffers(::Type{OperandLayouts{P,A,B}}) where {P,A,B} = stagebuffers(P)
guarded_pipeline(::Integer) = 1
guarded_pipeline(::Type{Pipeline{B,P,F}}) where {B,P,F} = Pipeline{1,P,false}
guarded_pipeline(::Type{OperandLayouts{P,A,B}}) where {P,A,B} = OperandLayouts{guarded_pipeline(P),A,B}

"""
    Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST}

`AT` atom, `STM x STN` atoms per subgroup, `WM x WN` subgroups per workgroup, `KA`
atoms deep per K block, `PAD = (a, b)` shared vectors of padding per row of A and B,
`EXACT` whether the problem tiles exactly (no guards), `G` column blocks per group of
workgroups (tile order), `I` the index type, `ST` a `Pipeline` policy or shared buffers (1, or 2: the next
block is fetched into registers while this one is multiplied, one barrier per block; a
prefetching `Pipeline` also takes a ring of three or more).
`PAD` entries may instead be [`Swizzle`](@ref)s of the unpadded rows ([`shared_layout`](@ref)).
`OperandLayouts{policy,LA,LB}` additionally specifies each shared tile's contiguous
dimension, `:r` (output rows/columns) or `:k`, independently of the matrix instruction.
"""
struct Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST} end

params(::Type{Config{AT,STM,STN,WM,WN,KA,PAD,E,G,I,ST}}) where {AT,STM,STN,WM,WN,KA,PAD,E,G,I,ST} =
    (; AT, STM, STN, WM, WN, KA, PAD, EXACT = E, G, I, ST = stagebuffers(ST), PIPE = ST)
atomof(cfg) = params(cfg).AT
bm(cfg) = (p = params(cfg); p.WM * p.STM * atom_m(p.AT))
bn(cfg) = (p = params(cfg); p.WN * p.STN * atom_n(p.AT))
bk(cfg) = (p = params(cfg); p.KA * atom_k(p.AT))
wgsize(cfg) = (p = params(cfg); p.WM * p.WN * lanes(p.AT))

# Large subgroup fragments use packed 16-byte staging. Prefetching pays for its
# additional live registers once each K block contains at least two atoms.
packed_staging(cfg) = packed_staging(params(cfg).PIPE, cfg)
function packed_staging(::Integer, cfg)
    p = params(cfg)
    p.AT <: Cooperative && atom_m(p.AT) == atom_n(p.AT) == 64 &&
        p.STM == p.STN == 1 && p.ST == 1 && p.EXACT
end
packed_staging(::Type{Pipeline{B,P,F}}, cfg) where {B,P,F} = P
packed_staging(::Type{OperandLayouts{P,A,B}}, cfg) where {P,A,B} = packed_staging(P, cfg)
prefetch_staging(cfg) = prefetch_staging(params(cfg).PIPE, cfg)
prefetch_staging(::Integer, cfg) = packed_staging(cfg) && bk(cfg) >= 32
prefetch_staging(::Type{Pipeline{B,P,F}}, cfg) where {B,P,F} = F && params(cfg).EXACT
prefetch_staging(::Type{OperandLayouts{P,A,B}}, cfg) where {P,A,B} = prefetch_staging(P, cfg)
smemtype(cfg::Type{<:Config}) = packed_staging(cfg) ? U4 : smemtype(atomof(cfg))
stagingtype(cfg) = atomof(cfg) <: Cooperative ? Float16 : Float32
sharedwidth(cfg) = sizeof(smemtype(cfg)) ÷ sizeof(stagingtype(cfg))

@inline vecdim(cfg::Type{<:Config}, op::Val) = shared_dim(params(cfg).PIPE, atomof(cfg), op)
@inline shared_dim(policy, atom, op) = vecdim(atom, op)
@inline shared_dim(::Type{OperandLayouts{P,A,B}}, atom, ::Val{:A}) where {P,A,B} = A
@inline shared_dim(::Type{OperandLayouts{P,A,B}}, atom, ::Val{:B}) where {P,A,B} = B

# The shared tile from its unpadded or `n`-padded rows `rows(n)` and its `PAD` entry.
shared_rows(pad::Integer, rows) = rows(pad)
shared_rows(pad::Swizzle, rows) = composition(pad, rows(0))
"""The shared tile of operand `op` (R rows of its m or n, BK deep) in shared VECTOR units:
vectors along the operand's shared vector dimension. `PAD[op]` describes how rows of
vectors avoid bank conflicts: an integer pads each row by that many vectors (CuTe: a
layout with a padded stride), a [`Swizzle`](@ref) permutes the unpadded tile's vectors
(CuTe: a swizzle composed with the layout)."""
@generated function shared_layout(::Type{C}, ::Val{op}) where {C<:Config,op}
    R = op === :A ? bm(C) : bn(C); sw = sharedwidth(C); pad = params(C).PAD[op === :A ? 1 : 2]
    rows(n) = vecdim(C, Val(op)) === :k ? Layout((R, bk(C) ÷ sw), (bk(C) ÷ sw + n, 1)) :
                                          Layout((R ÷ sw, bk(C)), (1, R ÷ sw + n))
    :($(shared_rows(pad, rows)))
end
"""The generated index of a shared vector: the `base` terms plus the vector's affine
offset, the sum of `terms`, through the layout's swizzle if it has one."""
shared_index(::Layout, base::Tuple, terms::Tuple) = Expr(:call, :+, base..., terms...)
shared_index(l::ComposedLayout{<:Swizzle}, base::Tuple, terms::Tuple) =
    Expr(:call, :+, base..., :($(l.outer)($(Expr(:call, :+, terms...)))))
# The affine layout under a swizzle.
affine_layout(l::Layout) = l
affine_layout(l::ComposedLayout) = affine_layout(l.inner)
# The shared layout's mode across rows of vectors (R rows along K, K columns along R).
row_mode(cfg, op::Symbol) = vecdim(cfg, Val(op)) === :k ? 1 : 2
"""Shared vectors per row of operand `op`'s tile: its shared layout's row stride."""
@inline smem_ld(cfg, op::Symbol) = layout_stride(affine_layout(shared_layout(cfg, Val(op))))[row_mode(cfg, op)]
"""Shared vectors one buffer of operand `op` takes: its rows times their stride."""
function smem_len(cfg, op::Symbol)
    l = affine_layout(shared_layout(cfg, Val(op))); i = row_mode(cfg, op)
    layout_shape(l)[i] * layout_stride(l)[i]
end
smem_bytes(cfg) = params(cfg).ST * (smem_len(cfg, :A) + smem_len(cfg, :B)) * sizeof(smemtype(cfg)) + scratch_bytes(cfg)
