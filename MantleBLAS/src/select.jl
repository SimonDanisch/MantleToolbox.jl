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

"""
    splitsfor(cfg, caps, M, N, K) -> Int

How many ranges to split K into: enough for four workgroups per core, at most 8, each
range at least 4 K blocks; 1 when the tiles already fill the device. Single-buffered
configs only. One workgroup per core was too few: 4096x64x4096 in fp16 on a 7900 XTX ran
28.6 TFLOPS at 2 splits and 35.6 at 4.
"""
function splitsfor(cfg, caps, M, N, K)
    params(cfg).ST == 1 || return 1
    t = tiles(cfg, M, N); target = 4 * max(caps.cores, 1)
    t >= target && return 1
    blocks = cld(K, bk(cfg))
    return clamp(min(cld(target, t), blocks ÷ 4), 1, 8)
end

"""The fp32 partial planes of a split product, one buffer per device and size, reused:
GPU memory is not allocated per call."""
const PARTIALS = Dict{Any,Any}()
partials(dev, M, N, S) = get!(() -> KI.allocate(dev, Float32, (M, N, S)), PARTIALS, (objectid(dev), M, N, S))

const CHOSEN = Dict{Any,Any}()

"""
    gemm!(C, A, B; α = 1, β = 0, bias = nothing, epi = identity, ranking = nothing) -> C

`C = epi.(α * A * B + β * C .+ bias)` on `C`'s device, the config from [`choose`](@ref),
K split ([`splitsfor`](@ref)) when the output has too few tiles to fill the device.
"""
function gemm!(C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity, ranking = nothing)
    dev = Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1])
    M, K = size(A); N = size(B, 2)
    if N == 1 && gemvok(A)
        S = get!(() -> gemvsplits(Mantle.caps(dev), M, K, eltype(A)), CHOSEN, (:gemv, objectid(dev), M, K, eltype(A)))
        runlaunches!(dev, gemv_launches(C, A, B, S, partials(dev, M, 1, S); α, β, bias, epi))
        return C
    end
    # selection is a host-side search over ~100 candidates: once per device, shape,
    # types and ranking (in Mantle this belongs in the device's state)
    cfg, splits = get!(CHOSEN, (objectid(dev), M, N, K, eltype(A), eltype(B), objectid(ranking))) do
        caps = Mantle.caps(dev)
        c = choose(caps, M, N, K, eltype(A), eltype(B); ranking)
        (c, splitsfor(c, caps, M, N, K))
    end
    if splits > 1
        P = partials(dev, M, N, splits)
        runlaunches!(dev, [launch(cfg, C, A, B; splits, partials = P), reduce_launch(C, P; α, β, bias, epi)])
        return C
    end
    # an exact cooperative-matrix config stores fragments whole and does not read C
    if params(cfg).AT === Coop && isexact(cfg) && !iszero(β)
        p = params(cfg)
        cfg = Config{p.AT, p.STM, p.STN, p.WM, p.WN, p.KA, p.PAD, false, p.G, p.I, p.ST}
    end
    runlaunches!(dev, [launch(cfg, C, A, B; α, β, bias, epi)])
    return C
end

"""
    gemvsplits(caps, M, K, T) -> Int

K ranges for a matrix-vector product: about one workgroup per core over the row blocks,
each range at least 64 columns, a power of two. At 4096 x 4096 fp16 on a 7900 XTX 32,
64 and 128 splits ran 0.83, 0.98 and 0.83 TFLOPS.
"""
function gemvsplits(caps, M, K, ::Type{T}) where {T}
    nrb = cld(cld(M, gemv_rows(T)), 256)
    S = nextpow(2, cld(max(caps.cores, 1), nrb))
    return clamp(S, 1, max(1, K ÷ 64))
end
