# ── configuration ────────────────────────────────────────────────────────────

"""
    Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST}

`AT` atom, `STM x STN` atoms per subgroup, `WM x WN` subgroups per workgroup, `KA`
atoms deep per K block, `PAD = (a, b)` shared vectors of padding per row of A and B,
`EXACT` whether the problem tiles exactly (no guards), `G` column blocks per group of
workgroups (tile order), `I` the index type, `ST` shared buffers (1, or 2: the next
block is fetched into registers while this one is multiplied, one barrier per block).
"""
struct Config{AT,STM,STN,WM,WN,KA,PAD,EXACT,G,I,ST} end

params(::Type{Config{AT,STM,STN,WM,WN,KA,PAD,E,G,I,ST}}) where {AT,STM,STN,WM,WN,KA,PAD,E,G,I,ST} =
    (; AT, STM, STN, WM, WN, KA, PAD, EXACT = E, G, I, ST)
atomof(cfg) = params(cfg).AT
bm(cfg) = (p = params(cfg); p.WM * p.STM * atom_m(p.AT))
bn(cfg) = (p = params(cfg); p.WN * p.STN * atom_n(p.AT))
bk(cfg) = (p = params(cfg); p.KA * atom_k(p.AT))
wgsize(cfg) = (p = params(cfg); p.WM * p.WN * lanes(p.AT))

# Large subgroup fragments use packed 16-byte staging. Prefetching pays for its
# additional live registers once each K block contains at least two atoms.
function packed_staging(cfg)
    p = params(cfg)
    p.AT <: Cooperative && atom_m(p.AT) == atom_n(p.AT) == 64 &&
        p.STM == p.STN == 1 && p.ST == 1 && p.EXACT
end
prefetch_staging(cfg) = packed_staging(cfg) && bk(cfg) >= 32
smemtype(cfg::Type{<:Config}) = packed_staging(cfg) ? U4 : smemtype(atomof(cfg))
stagingtype(cfg) = atomof(cfg) <: Cooperative ? Float16 : Float32
sharedwidth(cfg) = sizeof(smemtype(cfg)) ÷ sizeof(stagingtype(cfg))

"""Shared vectors per row of operand `op`'s tile (R rows of its m or n, BK deep)."""
function smem_ld(cfg, op::Symbol)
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
