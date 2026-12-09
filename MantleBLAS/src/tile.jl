# ── the workgroup tile ───────────────────────────────────────────────────────

"""
    GemmTile{AT,STM,STN,WM,WN,KA,L,EXACT,I}

The tile one workgroup computes: `WM x WN` subgroups of `L` lanes, each multiplying
`STM x STN` atoms `AT`, `KA` atoms deep per K tile. `EXACT`: the operation tiles exactly, so
no copy or store is guarded. `I`: the kernel's index type. A [`GemmPlan`](@ref) adds the
copies and their shared layouts, the pipeline and the traversal.
"""
struct GemmTile{AT,STM,STN,WM,WN,KA,L,EXACT,I} end

params(::Type{GemmTile{AT,STM,STN,WM,WN,KA,L,E,I}}) where {AT,STM,STN,WM,WN,KA,L,E,I} =
    (; AT, STM, STN, WM, WN, KA, L, EXACT = E, I)
atomof(tile) = params(tile).AT
bm(tile) = (p = params(tile); p.WM * p.STM * atom_m(p.AT))
bn(tile) = (p = params(tile); p.WN * p.STN * atom_n(p.AT))
bk(tile) = (p = params(tile); p.KA * atom_k(p.AT))
lanes(tile) = params(tile).L
wgsize(tile) = (p = params(tile); p.WM * p.WN * p.L)
isexact(tile) = params(tile).EXACT
tiles(tile, M, N) = cld(M, bm(tile)) * cld(N, bn(tile))
stagingtype(tile::Type{<:GemmTile}) = stagingtype(atomof(tile))
"""A tile's shared storage unit: 16 bytes, the shared store of one 128-bit global copy
(IREE's `kMaxVectorNumBits`; CUTLASS's builders size the copy atom by the operand's 128-bit
alignment): eight halves for matrix atoms, four floats for register tiles."""
smemtype(tile::Type{<:GemmTile}) = stagingtype(tile) === Float16 ? U4 : V4f
sharedwidth(tile::Type{<:GemmTile}) = 16 ÷ sizeof(stagingtype(tile))

"""The tile with every copy and store guarded, for an operation it does not divide."""
guardedtile(tile::Type{<:GemmTile}) = (p = params(tile); GemmTile{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,p.L,false,p.I})
