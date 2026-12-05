# ── configuration ────────────────────────────────────────────────────────────

"""Explicit staging policy: shared-buffer count, packed 16-byte matrix vectors,
and register prefetch for a single-buffered exact loop. Integer buffer counts
in `Config` retain the default policy for that instruction and tile."""
struct Pipeline{Buffers,Packed,Prefetch} end
stagebuffers(n::Integer) = n
stagebuffers(::Type{Pipeline{B,P,F}}) where {B,P,F} = B
guarded_pipeline(::Integer) = 1
guarded_pipeline(::Type{Pipeline{B,P,F}}) where {B,P,F} = Pipeline{1,P,false}

"""
    Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST}

`AT` atom, `STM x STN` atoms per subgroup, `WM x WN` subgroups per workgroup, `KA`
atoms deep per K block, `PAD = (a, b)` shared vectors of padding per row of A and B,
`EXACT` whether the problem tiles exactly (no guards), `G` column blocks per group of
workgroups (tile order), `I` the index type, `ST` a `Pipeline` policy or shared buffers (1, or 2: the next
block is fetched into registers while this one is multiplied, one barrier per block).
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
prefetch_staging(cfg) = prefetch_staging(params(cfg).PIPE, cfg)
prefetch_staging(::Integer, cfg) = packed_staging(cfg) && bk(cfg) >= 32
prefetch_staging(::Type{Pipeline{B,P,F}}, cfg) where {B,P,F} = F && B == 1 && params(cfg).EXACT
smemtype(cfg::Type{<:Config}) = packed_staging(cfg) ? U4 : smemtype(atomof(cfg))
stagingtype(cfg) = atomof(cfg) <: Cooperative ? Float16 : Float32
sharedwidth(cfg) = sizeof(smemtype(cfg)) ÷ sizeof(stagingtype(cfg))

"""Shared vectors per row of operand `op`'s tile (R rows of its m or n, BK deep)."""
@inline function smem_ld(cfg, op::Symbol)
    AT = atomof(cfg); pad = params(cfg).PAD[op === :A ? 1 : 2]
    R = op === :A ? bm(cfg) : bn(cfg)
    return vecdim(AT, Val(op)) === :k ? bk(cfg) ÷ sharedwidth(cfg) + pad : R ÷ sharedwidth(cfg) + pad
end
"""Shared vectors one buffer of operand `op` takes."""
function smem_len(cfg, op::Symbol)
    R = op === :A ? bm(cfg) : bn(cfg)
    return vecdim(atomof(cfg), Val(op)) === :k ? R * smem_ld(cfg, op) : bk(cfg) * smem_ld(cfg, op)
end
smem_bytes(cfg) = params(cfg).ST * (smem_len(cfg, :A) + smem_len(cfg, :B)) * sizeof(smemtype(cfg)) + scratch_bytes(cfg)
