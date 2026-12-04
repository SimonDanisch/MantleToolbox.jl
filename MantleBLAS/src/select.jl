# ── selection ────────────────────────────────────────────────────────────────

"""The atom a device multiplies `Ta x Tb` operands with: cooperative matrices when it has
16 x 16 x 16 fp16 ones at a 32-lane subgroup, scalar FMA otherwise."""
function atomfor(caps, ::Type{Ta}, ::Type{Tb}) where {Ta,Tb}
    Ta === Float16 && Tb === Float16 && caps.coopmat && caps.tile == 16 && caps.coopmatsubgroup == 32 && return Coop
    return FMA
end

"""Every tiling of `atom` the selector considers, exact and guarded."""
function candidates(::Type{Coop})
    [Config{Coop,STM,STN,WM,WN,KA,PAD,E,8,Int32,1}
     for (STM, STN, WM, WN) in ((4,4,2,2), (4,2,2,4), (2,4,4,2), (2,4,2,2), (4,2,2,2), (2,2,2,2))
     for KA in (1, 2) for PAD in ((2,2), (2,6)) for E in (true, false)]
end
function candidates(::Type{FMA})
    [Config{FMA{TM,TN},STM,STN,WM,WN,KA,(1,1),E,8,Int32,1}
     for (TM, TN) in ((2,2), (4,2), (2,4), (4,4)) for (STM, STN, WM, WN) in ((2,2,2,2), (1,1,2,2), (2,1,2,2), (1,2,2,2))
     for KA in (4, 8) for E in (true, false)]
end

isexact(cfg) = params(cfg).EXACT
fitsdevice(cfg, caps, ::Type{T}) where {T} =
    smem_bytes(cfg) <= caps.sharedbudget && wgsize(cfg) <= caps.workgrouplimit && legal(cfg, T)
tiles(cfg, M, N) = cld(M, bm(cfg)) * cld(N, bn(cfg))

"""
    choose(caps, M, N, K, Ta, Tb; ranking = nothing) -> Config

The config for an `M x N x K` product: candidates that fit the device, exact tilings
when any divides the shape (guarded ones otherwise). `ranking`, a device's measured
order of configs, wins where it has an opinion; otherwise the largest tile that still
gives every core a workgroup.
"""
function choose(caps, M, N, K, ::Type{Ta}, ::Type{Tb}; ranking = nothing) where {Ta,Tb}
    AT = atomfor(caps, Ta, Tb)
    fit = filter(c -> fitsdevice(c, caps, Ta), candidates(AT))
    exact = filter(c -> isexact(c) && M % bm(c) == 0 && N % bn(c) == 0 && K % bk(c) == 0, fit)
    pool = isempty(exact) ? filter(!isexact, fit) : exact
    isempty(pool) && throw(ArgumentError("no $AT config fits this device"))
    if ranking !== nothing
        for c in ranking
            # a ranked exact config stands for its guarded twin when the shape is ragged
            twin = isempty(exact) ? Config{(p = params(c); (p.AT, p.STM, p.STN, p.WM, p.WN, p.KA, p.PAD, false, p.G, p.I, p.ST))...} : c
            twin in pool && return twin
        end
    end
    cores = max(caps.cores, 1)
    filled = filter(c -> tiles(c, M, N) >= cores, pool)
    pick = isempty(filled) ? argmax(c -> tiles(c, M, N) * 1.0 / (bm(c) * bn(c)), pool) :
                             argmax(c -> (bm(c) * bn(c), -smem_bytes(c)), filled)
    return pick
end

const CHOSEN = Dict{Any,Any}()

"""
    gemm!(C, A, B; α = 1, β = 0, bias = nothing, epi = identity, ranking = nothing) -> C

`C = epi.(α * A * B + β * C .+ bias)` on `C`'s device, the config from [`choose`](@ref).
"""
function gemm!(C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity, ranking = nothing)
    dev = Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])
    M, K = size(A); N = size(B, 2)
    # selection is a host-side search over ~100 candidates: once per device, shape,
    # types and ranking (in Mantle this belongs in the device's state)
    cfg = get!(CHOSEN, (objectid(dev), M, N, K, eltype(A), eltype(B), objectid(ranking))) do
        choose(Mantle.caps(dev), M, N, K, eltype(A), eltype(B); ranking)
    end
    # an exact cooperative-matrix config stores fragments whole and does not read C
    if params(cfg).AT === Coop && isexact(cfg) && !iszero(β)
        p = params(cfg)
        cfg = Config{p.AT, p.STM, p.STN, p.WM, p.WN, p.KA, p.PAD, false, p.G, p.I, p.ST}
    end
    runlaunches!(dev, [launch(cfg, C, A, B; α, β, bias, epi)])
    return C
end
