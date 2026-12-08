# ── selection ────────────────────────────────────────────────────────────────

"""
    ExecutionChoice(config, splits; workgroup_bound=nothing)

A Config type or immutable GemmPlan and its measured split-K count. Entries of this type in
`gemm!(...; ranking=...)` keep both choices exactly; an entry that is illegal for
the current operation is skipped. Plain `Config` entries retain heuristic
splitting and layout adaptation. `workgroup_bound` is an optional compiler maximum,
separate from the actual launch size; `nothing` preserves compiler defaults.
Timing rankings apply to the operation measured. The `.config` field preserves
the supplied recipe; internal preparation metadata is not part of choice identity.
"""
struct ExecutionChoice{Recipe,Proof}
    config::Recipe
    splits::Int
    workgroup_bound::Union{Nothing,Int}
    prepared::Proof
    function ExecutionChoice{R,P}(recipe,splits,bound,proof) where {R,P}
        splits >= 1 || throw(ArgumentError("splits must be positive"))
        bound === nothing || bound > 0 || throw(ArgumentError("workgroup_bound must be positive"))
        new{R,P}(recipe,Int(splits),bound===nothing ? nothing : Int(bound),proof)
    end
end
ExecutionChoice(config::Type{C},splits::Integer;workgroup_bound::Union{Nothing,Integer}=nothing) where {C<:Config} =
    ExecutionChoice{Type{C},Nothing}(config,splits,workgroup_bound,nothing)
ExecutionChoice(plan::GemmPlan,splits::Integer;workgroup_bound::Union{Nothing,Integer}=nothing) =
    ExecutionChoice{typeof(plan),Nothing}(plan,splits,workgroup_bound,nothing)
Base.:(==)(a::ExecutionChoice,b::ExecutionChoice) =
    a.config==b.config && a.splits==b.splits && a.workgroup_bound==b.workgroup_bound
Base.isequal(a::ExecutionChoice,b::ExecutionChoice) =
    isequal(a.config,b.config) && a.splits==b.splits && isequal(a.workgroup_bound,b.workgroup_bound)
Base.hash(c::ExecutionChoice,h::UInt) = hash((c.config,c.splits,c.workgroup_bound),h)
execution_recipe(choice::ExecutionChoice)=choice.prepared===nothing ? choice.config : choice.prepared
recipe_config(c::Type{<:Config})=c
recipe_config(p::GemmPlan)=plan_config(p)

"""Default instruction from the device's fp16-to-fp32 matrix table, or scalar FMA."""
function atomfor(caps, ::Type{Ta}, ::Type{Tb}) where {Ta,Tb}
    if Ta === Float16 && Tb === Float16 && caps.coopmat && caps.coopmatsubgroup == 32
        s = Mantle.bestshape(caps, Float16, Float32)
        s === nothing || return Cooperative{s.M,s.N,s.K}
    end
    return FMA
end

supported(::Type{<:FMA}, caps, ::Type, ::Type) = true
supported(::Type{OuterProduct{TM,TN,LM,LN}}, caps, ::Type, ::Type) where {TM,TN,LM,LN} =
    TM > 0 && TN > 0 && TM % 4 == TN % 4 == 0 &&
    ispow2(LM) && ispow2(LN) && LM * LN in (32,64)
function supported(::Type{Cooperative{M,N,K}}, caps, ::Type{Ta}, ::Type{Tb}) where {M,N,K,Ta,Tb}
    Ta === Float16 && Tb === Float16 && caps.coopmatsubgroup == 32 &&
        Mantle.supports(caps, Mantle.MatrixShape(Float16, Float32, M, N, K, Mantle.SubgroupScope()))
end

"""Every tiling of `atom` the selector considers, exact and guarded."""
function candidates(::Type{AT}) where {AT<:Cooperative}
    if atom_m(AT) > 16 || atom_n(AT) > 16 || atom_k(AT) > 16
        return [Config{AT,SM÷atom_m(AT),SN÷atom_n(AT),WM,WN,BK÷atom_k(AT),PAD,E,8,Int32,1}
                for (SM,SN) in ((32,32),(32,64),(64,32),(64,64))
                if SM % atom_m(AT) == SN % atom_n(AT) == 0
                for (WM,WN) in ((2,2),(1,2),(2,1),(1,4),(4,1)) for BK in (16,32,64)
                if BK % atom_k(AT) == 0
                for PAD in ((1,1),(2,2),(2,6)) for E in (true,false)]
    end
    # Keep physical output tiles comparable across instruction shapes.
    sm, sn = max(1, 16 ÷ atom_m(AT)), max(1, 16 ÷ atom_n(AT))
    [Config{AT,sm*STM,sn*STN,WM,WN,KA,PAD,E,8,Int32,1}
     for (STM, STN, WM, WN) in ((4,4,2,2), (4,2,2,4), (2,4,4,2), (2,4,2,2), (4,2,2,2), (2,2,2,2),
                               (3,4,2,2), (3,4,4,2), (3,2,4,2), (3,2,2,4), (6,4,2,2))
     for KA in (1, 2, 4) for PAD in ((2,2), (2,6)) for E in (true, false)]
end

"""Legal candidates from every instruction shape in the device's table, for measured
tuning. Flexible dimensions (`caps.shape_ranges`) add the bounded `flexiblecandidates`."""
function candidates(caps, ::Type{Ta}, ::Type{Tb}) where {Ta,Tb}
    default = atomfor(caps, Ta, Tb)
    atoms = Any[default]
    default === FMA && push!(atoms, OuterProduct)
    if default <: Cooperative
        for s in caps.shapes
            # An integer entry's extents can be legal for fp16 only through a range.
            s.ab === Ta && s.acc === Float32 || continue
            at = Cooperative{s.M,s.N,s.K}
            supported(at, caps, Ta, Tb) && !(at in atoms) && push!(atoms, at)
        end
    end
    filter(c -> fitsdevice(c, caps, Ta) && legal(c, Tb), vcat(candidates.(atoms)...))
end
function candidates(::Type{FMA})
    [Config{FMA{TM,TN},STM,STN,WM,WN,KA,(1,1),E,8,Int32,1}
     for (TM, TN) in ((2,2), (4,2), (2,4), (4,4)) for (STM, STN, WM, WN) in ((2,2,2,2), (1,1,2,2), (2,1,2,2), (1,2,2,2))
     for KA in (4, 8) for E in (true, false)]
end

function candidates(::Type{OuterFMA})
    [Config{OuterFMA{TM,TN},STM,STN,WM,WN,KA,(1,1),E,8,Int32,1}
     for (TM,TN) in ((4,4),(8,4),(4,8))
     for (STM,STN,WM,WN) in ((2,2,2,2),(1,1,2,2),(2,1,2,2),(1,2,2,2))
     for KA in (8,16,32) for E in (true,false)]
end

function candidates(::Type{OuterProduct})
    vcat(candidates(OuterFMA),
        [Config{OuterProduct{TM,TN,LM,LN},STM,STN,2,2,KA,(1,1),E,8,Int32,Pipeline{1,false,true}}
         for (LM,LN) in ((8,4),(4,8)) for (TM,TN) in ((4,4),(4,8),(8,4))
         for (STM,STN) in ((2,2),(1,2),(2,1)) for KA in (16,32) for E in (true,false)])
end

isexact(cfg) = params(cfg).EXACT
# Selection specializes its decisions on the configuration (`::Type{C}`), so the properties
# of a chosen configuration fold to constants: one dynamic call per decision, never a walk
# of its parameters. Property checks that tuning applies to hundreds of configurations stay
# unspecialized and inline, which folds them inside a specialized decision without compiling
# one method per configuration.
@inline fitsdevice(cfg, caps, ::Type{T}) where {T} =
    fitslimits(cfg, caps) && legal(cfg, T) && supported(atomof(cfg), caps, T, T)
fitslimits(cfg, caps) = smem_bytes(cfg) <= caps.sharedbudget && wgsize(cfg) <= caps.workgrouplimit
# Fits the device for inputs `Ta` and `Tb`; with one input type fitsdevice already asked for its atom.
fitsinputs(cfg::Type{C}, caps, ::Type{Ta}, ::Type{Tb}) where {C<:Config,Ta,Tb} =
    fitsdevice(cfg, caps, Ta) && legal(cfg, Tb) && (Ta === Tb || supported(atomof(cfg), caps, Ta, Tb))
tiles(cfg, M, N) = cld(M, bm(cfg)) * cld(N, bn(cfg))

# The 64x64 prefetched tile avoids a reduction on these short products, even
# with fewer output tiles than reported cores. Larger products keep their
# greater operand reuse; narrow products retain the general split policy.
short64product(caps, M, N, K) = caps.cores > 0 && caps.subgroup >= 64 &&
    min(M,N) >= 512 && M * N <= 1024^2 && M % 64 == N % 64 == 0 &&
    256 <= K <= 1024 && K % 32 == 0 && (M ÷ 64) * (N ÷ 64) >= cld(caps.cores, 2)

"""Measured starting points, expressed by matrix capability, subgroup width and
problem geometry. Unsupported, ragged and small problems retain the general
selector below; an explicit tuning ranking always takes precedence."""
function preferredconfig(caps, M, N, K, ::Type{Ta}, ::Type{Tb}; Tc=nothing, layouts=(:r,:k)) where {Ta,Tb}
    if Tc === Float16 && short64product(caps, M, N, K) && supported(Coop, caps, Ta, Tb)
        c = Config{Coop,2,2,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,true}}
        c = operandconfig(c, caps, Ta, Tb, layouts)
        fitsinputs(c, caps, Ta, Tb) && return c
    end
    if Tc === Float16 && caps.cores > 0 && 256 <= K <= 1024 && K % 32 == 0 &&
       M % 64 == N % 64 == 0 && caps.cores <= (M ÷ 64) * (N ÷ 64) < 4caps.cores &&
       supported(Cooperative{32,32,16}, caps, Ta, Tb)
        # A small tile supplies enough independent work for short products.
        # Keeping their accumulation in one dispatch avoids partial output and
        # a separate reduction, including for narrow and transposed operands.
        c = Config{Cooperative{32,32,16},1,1,2,2,2,(1,1),true,1,Int32,Pipeline{1,true,true}}
        c = operandconfig(c, caps, Ta, Tb, layouts)
        fitsinputs(c, caps, Ta, Tb) && return c
    end
    if Tc === Float16 && layouts != (:r,:k) && M >= 512 && M % 128 == 64 &&
       N % 128 == 0 && K >= 512 && K % 64 == 0 &&
       supported(Cooperative{64,32,16}, caps, Ta, Tb)
        # Matching shared layouts makes wide input loads possible for transposes.
        # A deeper prefetched tile then amortizes staging and barriers. Keep the
        # existing tile when this geometry still needs a split-K reduction.
        c = Config{Cooperative{64,32,16},1,1,1,4,4,(1,1),true,8,Int32,Pipeline{1,true,true}}
        c = operandconfig(c, caps, Ta, Tb, layouts)
        fitsinputs(c, caps, Ta, Tb) && splitsfor(c, caps, M, N, K) == 1 && return c
    end
    c = if supported(Cooperative{64,64,16}, caps, Ta, Tb)
        if N <= 64
            Config{Cooperative{64,32,16},1,1,2,2,4,(2,2),true,8,Int32,1}
        elseif M % 128 != 0
            # A 64-row tile avoids a partially occupied final 128-row tile.
            if Tc === Float16
                Config{Cooperative{64,64,16},1,1,1,2,1,(1,1),true,1,Int32,1}
            elseif Tc === Float32 && K >= 512
                # Packed operands reduce staging traffic for the 64-row tile.
                # A 32-deep block keeps more workgroups resident than BK=64.
                Config{Cooperative{64,32,16},1,1,1,4,2,(1,1),true,8,Int32,Pipeline{1,true,false}}
            elseif K <= 1024
                Config{Cooperative{64,32,16},1,1,1,4,4,(2,2),true,8,Int32,1}
            else
                Config{Cooperative{64,32,16},1,1,1,4,2,(2,2),true,8,Int32,1}
            end
        elseif M * N <= 512^2 && 256 <= K <= 512 && M % 64 == N % 64 == 0 &&
               (M ÷ 64) * (N ÷ 64) >= max(caps.cores, 1)
            # A 64x64 tile fills the device without paying for split-K partials.
            Config{Cooperative{32,32,16},1,1,2,2,2,(1,1),true,1,Int32,Pipeline{1,true,true}}
        elseif M * N <= 1024^2
            # Packed reads also help smaller matrix atoms. Prefetching benefits
            # half output; fp32 output and split-K partials prefer fewer registers.
            packed = Config{Cooperative{32,64,16},1,1,4,1,2,(1,1),true,8,Int32,Pipeline{1,true,false}}
            Tc === Float16 && splitsfor(packed, caps, M, N, K) == 1 ?
                Config{Cooperative{32,64,16},1,1,4,1,2,(1,1),true,8,Int32,Pipeline{1,true,true}} : packed
        else
            # Large products benefit from reusing B across consecutive row tiles.
            K >= 1024 && M * N >= 4096^2 ? Config{Cooperative{64,64,16},1,1,2,2,2,(1,1),true,1,Int32,1} :
                                           Config{Cooperative{64,64,16},1,1,2,2,2,(1,1),true,8,Int32,1}
        end
    elseif supported(Coop, caps, Ta, Tb) && caps.subgroup >= 64 && M % 128 != 0
        # A 192-row tile fills these products without a partial 128-row tile.
        # Its wider K block overlaps the next operand fetch with matrix work.
        Config{Coop,3,4,4,2,4,(0,1),true,8,Int32,Pipeline{1,true,true}}
    elseif supported(Coop, caps, Ta, Tb) && caps.subgroup >= 64 && caps.cores > 0 &&
           Tc === Float16 && layouts == (:r,:k) && min(M,N) >= 1024 &&
           256 <= K <= 512 && (M ÷ 128) * (N ÷ 128) >= caps.cores
        # Short products with a full grid benefit from the same packed tile,
        # with shape constants selected by launch's shared policy with tuning.
        Config{Coop,4,4,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,false}}
    elseif supported(Coop, caps, Ta, Tb) && caps.subgroup >= 64 &&
           Tc === Float16 && min(M,N) >= 2048 && K >= 1024
        # Packed shared tiles reduce staging instructions for large products.
        layouts == (:r,:k) ? Config{Coop,4,4,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,false}} :
                             Config{Coop,4,4,2,2,2,(0,1),true,8,Int32,Pipeline{1,true,false}}
    elseif Ta === Tb === Float32 && caps.cores > 0 && caps.subgroup >= 32 && min(M,N) >= 64
        if caps.subgroup >= 64
            if M % 128 != 0
                # The long-K 64-row tile benefits from overlapping operand reads;
                # short products retain the smaller register footprint.
                K >= 1024 ? Config{OuterFMA{4,4},1,2,2,2,32,(1,1),true,8,Int32,Pipeline{1,false,true}} :
                            Config{OuterFMA{4,4},1,2,2,2,16,(1,1),true,8,Int32,Pipeline{1,false,false}}
            elseif N <= 64 || M * N <= 2048^2
                Config{OuterFMA{4,4},2,1,2,2,16,(1,1),true,8,Int32,1}
            elseif K < 512
                Config{OuterFMA{4,8},2,1,2,2,8,(1,1),true,8,Int32,1}
            else
                Config{OuterFMA{4,8},2,1,2,2,16,(1,1),true,8,Int32,1}
            end
        elseif N <= 64
            Config{OuterFMA{4,4},2,1,2,2,16,(1,1),true,8,Int32,1}
        elseif M % 128 != 0
            K >= 1024 && Tc === Float32 || return nothing
            Config{OuterFMA{4,4},1,2,2,2,32,(1,1),true,8,Int32,Pipeline{1,false,true}}
        elseif M * N <= 1024^2
            if layouts == (:r,:k) && K >= 256 && N % 64 == 0 &&
               (M ÷ 128) * (N ÷ 64) >= 2caps.cores
                # More work per lane and a 32-lane grid improve operand reuse
                # when the 128x64 tile still provides two workgroups per core.
                Config{OuterProduct{4,4,8,4},2,2,2,2,16,(1,1),true,8,Int32,Pipeline{1,false,true}}
            else
                Config{OuterFMA{4,4},1,2,2,2,16,(1,1),true,8,Int32,2}
            end
        elseif K >= 1024 && Tc === Float32
            Config{OuterProduct{4,8,8,4},2,2,2,2,16,(1,1),true,8,Int32,Pipeline{1,false,true}}
        else
            Config{OuterFMA{4,4},2,2,2,2,32,(1,1),true,8,Int32,1}
        end
    else
        return nothing
    end
    # Every tile above is a constant type: building one from runtime parameters costs as
    # much as the rest of the selection.
    return exactfit(c, caps, M, N, K, Ta, Tb)
end
exactfit(c::Type{C}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}) where {C<:Config,Ta,Tb} =
    M % bm(c) == N % bn(c) == K % bk(c) == 0 && fitsinputs(c, caps, Ta, Tb) ? c : nothing

"""
    choose(caps, M, N, K, Ta, Tb; Tc = nothing, ranking = nothing, layouts = (:r,:k)) -> Config

The config for an `M x N x K` product: the first legal configuration in `ranking`,
when supplied, then a measured capability/shape choice when one applies.
For `ExecutionChoice` entries this returns only their configuration; `gemm!`
also validates and preserves their split count and compiler bound.
Otherwise choose exact tilings when available, and the largest tile
that still gives every core a workgroup, preferring K blocks up to 32 elements.
With no reported core count, use a conservative 64 x 64 tile before measured tuning.
`Tc` enables output-type-specific choices; omit it when the output type is unknown.
`layouts` describes the contiguous input dimensions, as returned by `inputlayouts`.
Shared operands follow these layouts where supported and within the device budget.
"""
function choose(caps, M, N, K, ::Type{Ta}, ::Type{Tb}; Tc = nothing, ranking = nothing, layouts = (:r,:k)) where {Ta,Tb}
    c = chooseconfig(caps, M, N, K, Ta, Tb; Tc, ranking, layouts)
    c isa ExecutionChoice && return c.config
    return operandconfig(c, caps, Ta, Tb, layouts)
end

function rankedconfig(c::Type{C}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}) where {C<:Config,Ta,Tb}
    if isexact(c) && !(M % bm(c) == N % bn(c) == K % bk(c) == 0)
        params(c).ST == 1 || return nothing
        c = guardedconfig(c)
    end
    return fitsinputs(c, caps, Ta, Tb) ? c : nothing
end
rankedconfig(c::ExecutionChoice, caps, M, N, K, Ta, Tb) =
    # Config-only inspection has no backend to query for compiler-option support.
    executionlegal(c, caps, M, N, K, Ta, Tb, false; workgroup_bound_supported=true) ? c : nothing

function chooseconfig(caps, M, N, K, ::Type{Ta}, ::Type{Tb}; Tc, ranking, layouts) where {Ta,Tb}
    if ranking !== nothing
        for entry in ranking
            c = rankedconfig(entry, caps, M, N, K, Ta, Tb)
            c === nothing || return c
        end
    end
    preferred = preferredconfig(caps, M, N, K, Ta, Tb; Tc, layouts)
    preferred === nothing || return preferred
    return poolconfig(caps, M, N, K, atomfor(caps, Ta, Tb), Ta, Tb)
end

"""
    splitsfor(cfg, caps, M, N, K) -> Int

How many ranges to split K into: enough for one to four workgroups per core, depending
on tile area, at most 8, each range at least 4 K blocks. Single-buffered
configs only. One workgroup per core was too few: 4096x64x4096 in fp16 on a 7900 XTX ran
28.6 TFLOPS at 2 splits and 35.6 at 4.
"""
function splitsfor(cfg::Type{C}, caps, M, N, K) where {C<:Config}
    params(cfg).ST == 1 || return 1
    t = tiles(cfg, M, N); cores = max(caps.cores, 1)
    atomof(cfg) === Coop && bm(cfg) == bn(cfg) == 64 && prefetch_staging(cfg) &&
        short64product(caps, M, N, K) && return 1
    # Short products already filling every core lose more to partial writes and
    # reduction than they gain from additional workgroups with this small atom.
    atomof(cfg) === Cooperative{32,32,16} && 256 <= K <= 1024 && t >= cores && return 1
    # Large tiles carry enough work to avoid additional partial writes/reduction
    # once every core is occupied. Small tiles need more groups to hide latency:
    # 4096x64x4096 on the RTX drops from 22 to 16 TFLOPS without splitting.
    target = clamp(cld(128 * 128, bm(cfg) * bn(cfg)), 1, 4) * cores
    t >= target && return 1
    blocks = cld(K, bk(cfg))
    return clamp(min(cld(target, t), blocks ÷ 4), 1, 8)
end

const CHOSEN = Dict{Any,Any}()

function guardedconfig(cfg)
    p = params(cfg)
    Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,p.PAD,false,p.G,p.I,guarded_pipeline(p.PIPE)}
end
guardedcandidates(::Type{AT}) where {AT} = map(guardedconfig, candidates(AT))

"""What selection compares of one tile in a candidate table: its sizes, whether it is
exact, and its atom's index in the table's atoms, whose device support the caps decide."""
struct CandidateTile
    config::DataType
    atom::Int
    bm::Int
    bn::Int
    bk::Int
    smem::Int
    wgsize::Int
    exact::Bool
end
bm(t::CandidateTile) = t.bm
bn(t::CandidateTile) = t.bn
bk(t::CandidateTile) = t.bk
smem_bytes(t::CandidateTile) = t.smem
wgsize(t::CandidateTile) = t.wgsize
isexact(t::CandidateTile) = t.exact

"""
    candidatetable(list, AT, Ta, Tb) -> (atoms, tiles)

The configurations `list(AT)` whose staging is legal for inputs `Ta` and `Tb`, in order, as
[`CandidateTile`](@ref)s, and the distinct atoms they use. Derived once per signature: a
selection over the list then compares numbers, and asks the caps once per atom.
"""
@generated function candidatetable(::L, ::Type{AT}, ::Type{Ta}, ::Type{Tb}) where {L,AT,Ta,Tb}
    configs = filter(c -> legal(c, Ta, true) && legal(c, Tb, true), L.instance(AT))
    atoms = unique(map(atomof, configs))
    tiles = Tuple(CandidateTile(c, findfirst(isequal(atomof(c)), atoms), bm(c), bn(c), bk(c), smem_bytes(c),
                                wgsize(c), isexact(c)) for c in configs)
    return (Tuple(atoms), tiles)
end

# `(i, key)` replaces `best` where `key` is larger: the first maximum, as `argmax` keeps it.
firstmax(best, i, key) = best[1] == 0 || isless(best[2], key) ? (i, key) : best

"""The general choice among `candidates(AT)`: exact tilings when available, and the largest
tile that still gives every core a workgroup, preferring K blocks up to 32 elements."""
function poolconfig(caps, M, N, K, ::Type{AT}, ::Type{Ta}, ::Type{Tb}) where {AT,Ta,Tb}
    atoms, table = candidatetable(candidates, AT, Ta, Tb)
    supports = map(A -> supported(A, caps, Ta, Ta), atoms)
    cores = max(caps.cores, 1)
    # Unknown core count is not evidence that a device benefits from the largest
    # register tile. A 64x64 tile is over twice as fast as 128x128 on WebGPU here.
    area(c) = caps.cores == 0 ? min(bm(c), 64) * min(bn(c), 64) : bm(c) * bn(c)
    filling(c) = (area(c), min(bk(c), 32), -smem_bytes(c))
    # The pool is the exact tiles dividing the problem, else the guarded ones. Its pick is
    # the first largest `filling` of the tiles filling every core, else the first largest
    # `spread`. One pass keeps both picks of both pools.
    exactspread = guardedspread = (0, (0.0, 0, 0))
    exactfilling = guardedfilling = (0, (0, 0, 0))
    for i in eachindex(table)
        c = table[i]
        fitslimits(c, caps) && supports[c.atom] || continue
        exact = isexact(c)
        exact && !(M % bm(c) == 0 && N % bn(c) == 0 && K % bk(c) == 0) && continue
        t = tiles(c, M, N)
        spread = (t * 1.0 / (bm(c) * bn(c)), min(bk(c), 32), -smem_bytes(c))
        if exact
            exactspread = firstmax(exactspread, i, spread)
            t >= cores && (exactfilling = firstmax(exactfilling, i, filling(c)))
        else
            guardedspread = firstmax(guardedspread, i, spread)
            t >= cores && (guardedfilling = firstmax(guardedfilling, i, filling(c)))
        end
    end
    pool, filled = exactspread[1] == 0 ? (guardedspread[1], guardedfilling[1]) : (exactspread[1], exactfilling[1])
    pool == 0 && throw(ArgumentError("no $AT config fits this device"))
    return table[filled == 0 ? pool : filled].config
end

"The first guarded twin of `candidates(AT)` that `rankedconfig` accepts, or `nothing`."
function firstguarded(caps, ::Type{AT}, ::Type{Ta}, ::Type{Tb}) where {AT,Ta,Tb}
    atoms, table = candidatetable(guardedcandidates, AT, Ta, Tb)
    supports = map(A -> supported(A, caps, Ta, Ta) && supported(A, caps, Ta, Tb), atoms)
    for c in table
        fitslimits(c, caps) && supports[c.atom] && return c.config
    end
    return nothing
end

# Scratch can push an otherwise legal exact tile over the memory budget. Try its guarded
# twin first, then the guarded tiles of the device's atom, then `choose`'s pick.
function guardedalternative(cfg::Type{C}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}) where {C<:Config,Ta,Tb}
    twin = rankedconfig(guardedconfig(cfg), caps, M, N, K, Ta, Tb)
    twin === nothing || return operandconfig(twin, caps, Ta, Tb, (:r,:k))
    other = firstguarded(caps, atomfor(caps, Ta, Tb), Ta, Tb)
    other === nothing || return operandconfig(other, caps, Ta, Tb, (:r,:k))
    return choose(caps, M, N, K, Ta, Tb)
end

function inputlayouts(A, B)
    a = gemmstrides(A); b = gemmstrides(B)
    # Strided operands keep the default shared orientation and element gathers.
    la = contiguous(a[3], a[4]); lb = contiguous(b[4], b[3])
    return (la === :none ? :r : la, lb === :none ? :k : lb)
end

"Match cooperative staging to input strides when the resulting tile fits."
function operandconfig(cfg::Type{C}, caps, ::Type{Ta}, ::Type{Tb}, layouts) where {C<:Config,Ta,Tb}
    p = params(cfg)
    p.AT <: Cooperative || return cfg
    # A supplied layout policy is explicit, including in an autotuned ranking.
    p.PIPE isa Type && p.PIPE <: OperandLayouts && return cfg
    la, lb = layouts
    la === vecdim(cfg, Val(:A)) && lb === vecdim(cfg, Val(:B)) && return cfg
    return operandconfig(cfg, caps, Ta, Tb, Val(la), Val(lb))
end
# Specialized on the layouts, so the new configuration is a constant, not built per call.
function operandconfig(cfg::Type{C}, caps, ::Type{Ta}, ::Type{Tb}, ::Val{la}, ::Val{lb}) where {C<:Config,Ta,Tb,la,lb}
    p = params(cfg)
    policy = OperandLayouts{p.PIPE,la,lb}
    # Row-major A must not inherit the unpadded column-major tile's bank stride.
    pad = (la === :k ? max(1, p.PAD[1]) : p.PAD[1], p.PAD[2])
    c = Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,pad,p.EXACT,p.G,p.I,policy}
    return fitsdevice(c, caps, Ta) && legal(c, Tb) ? c : cfg
end

function executionconfig(cfg::Type{C}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}, guarded_output) where {C<:Config,Ta,Tb}
    splits = splitsfor(cfg, caps, M, N, K)
    splits == 1 && atomof(cfg) <: Cooperative && isexact(cfg) && guarded_output || return cfg, splits
    guarded = guardedalternative(cfg, caps, M, N, K, Ta, Tb)
    return guarded, splitsfor(guarded, caps, M, N, K)::Int
end

"""The execution of a selected `cfg`: its operand layouts ([`operandconfig`](@ref)), split
count and guarded twin ([`executionconfig`](@ref)). Specialized on the configuration, so
selection makes one dynamic call here."""
function executionchoice(cfg::Type{C}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}, layouts, guarded_output) where {C<:Config,Ta,Tb}
    c = operandconfig(cfg, caps, Ta, Tb, layouts)
    # A layout policy is a new configuration, which `operandconfig` returns unchanged.
    c === cfg || return executionchoice(c, caps, M, N, K, Ta, Tb, layouts, guarded_output)
    guarded, splits = executionconfig(cfg, caps, M, N, K, Ta, Tb, guarded_output)
    # `cfg` itself, not the equal `guarded`, keeps the choice's type a constant.
    return guarded === cfg ? ExecutionChoice(cfg, splits) : ExecutionChoice(guarded, splits)
end

"Whether an explicit execution choice can run unchanged for this operation."
function executionlegal(choice::ExecutionChoice{<:Type{<:Config}}, caps, M, N, K, ::Type{Ta}, ::Type{Tb}, guarded_output;
                        workgroup_bound_supported=false) where {Ta,Tb}
    cfg, splits = choice.config, choice.splits
    bound = choice.workgroup_bound
    bound === nothing || (workgroup_bound_supported && wgsize(cfg) <= bound <= caps.workgrouplimit) || return false
    fitsinputs(cfg, caps, Ta, Tb) || return false
    isexact(cfg) && !(M % bm(cfg) == N % bn(cfg) == K % bk(cfg) == 0) && return false
    splits > 1 && params(cfg).ST != 1 && return false
    splits == 1 && atomof(cfg) <: Cooperative && isexact(cfg) && guarded_output && return false
    return true
end

function chooseexecution(caps, M, N, K, ::Type{Ta}, ::Type{Tb}; Tc=nothing, ranking=nothing,
                         layouts=(:r,:k), guarded_output=false, workgroup_bound_supported=false) where {Ta,Tb}
    if ranking !== nothing
        for entry in ranking
            if entry isa ExecutionChoice
                executionlegal(entry, caps, M, N, K, Ta, Tb, guarded_output;
                               workgroup_bound_supported) && return entry
            else
                cfg = rankedconfig(entry, caps, M, N, K, Ta, Tb)
                cfg === nothing && continue
                return executionchoice(cfg, caps, M, N, K, Ta, Tb, layouts, guarded_output)
            end
        end
    end
    cfg = chooseconfig(caps, M, N, K, Ta, Tb; Tc, ranking=nothing, layouts)
    return executionchoice(cfg, caps, M, N, K, Ta, Tb, layouts, guarded_output)
end

guardedoutput(output, β=0f0) = !iszero(β) || !wideok(output, (output[3], output[4]))

"""
    gemm!(C, A, B; α = 1, β = 0, bias = nothing, epi = identity, ranking = nothing) -> C

`C = epi.(α * A * B + β * C .+ bias)` on `C`'s device: a choice installed by `tune`, else
the device's default plan where it applies to the operation, else the config from
[`choose`](@ref), K split ([`splitsfor`](@ref)) when the output has too few tiles to fill the device.
The output must not alias either input, which remains read-only during the product.
"""
function gemm!(C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity, ranking = nothing)
    M, N, K = checkdims(C, A, B)
    (M == 0 || N == 0) && return C
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(gemmstrides(C)[1]))
    if N == 1 && gemvok(A)
        launch!(dev, gemv_launches(C, A, B, gemvpolicy(dev, M, K, eltype(A)); α, β, bias, epi))
        return C
    end
    choice = selectexecution(dev,C,A,B,M,N,K; α,β,bias,epi,ranking)
    launch!(dev, gemm_launches(choice, C, A, B; α, β, bias, epi))
    return C
end

"""
    gemm_launches(choice, C, A, B; partials = nothing, α, β, bias, epi) -> Vector{KernelLaunch}

The launches of `choice` for `C = epi.(α * A * B + β * C .+ bias)`. A split product writes
the caller's `partials`, else fp32 planes it owns (`Mantle.splitscratch`): two programs
never share them.
"""
function gemm_launches(choice::ExecutionChoice, C, A, B; partials = nothing,
                       α = 1f0, β = 0f0, bias = nothing, epi = identity)
    recipe, splits, bound = execution_recipe(choice), choice.splits, choice.workgroup_bound
    splits == 1 && return [launch(recipe, C, A, B; α, β, bias, epi, workgroup_bound = bound)]
    M, N = size(C)
    P = partials === nothing ? Mantle.splitscratch(C, M, N, splits) : partials
    return [launch(recipe, C, A, B; splits, partials = P, workgroup_bound = bound),
            reduce_launch(C, P; α, β, bias, epi)]
end

function selectexecution(dev,C,A,B,M,N,K; α=1f0,β=0f0,bias=nothing,epi=identity,ranking=nothing)
    if ranking === nothing && defaultoperation(α,β,bias,epi)
        measured = measuredchoice(dev,C,A,B,M,N,K)
        measured === nothing || return measured
    end
    defaultexecution(dev,C,A,B,M,N,K; α,β,bias,epi,ranking)
end

"The choice `gemm!` makes without an installed tuning: the reference `tune` measures."
function defaultexecution(dev,C,A,B,M,N,K; α=1f0,β=0f0,bias=nothing,epi=identity,ranking=nothing)
    if ranking !== nothing
        # A stateful iterator must be consumed once, not by both plan detection
        # and selection. Existing tuple/vector rankings keep their fast path.
        ranking=reusable_ranking(ranking)
        has_plan_ranking(ranking) && return select_plan_ranking(dev,C,A,B,M,N,K,ranking;α,β,bias,epi)
    end
    output = gemmstrides(C)
    guarded_output = guardedoutput(output, β)
    layouts = inputlayouts(A, B)
    if ranking === nothing
        planned = defaultplans(dev, eltype(A), eltype(B), eltype(C), layouts)
        planned === nothing || return select_plan_ranking(dev,C,A,B,M,N,K,planned;α,β,bias,epi)
    end
    return get!(CHOSEN, (:gemm_execution_policy, objectid(dev), M, N, K, eltype(A), eltype(B), eltype(C), objectid(ranking), guarded_output, layouts)) do
        caps = Mantle.caps(dev)
        chooseexecution(caps, M, N, K, eltype(A), eltype(B); Tc=eltype(C), ranking, layouts, guarded_output,
                        workgroup_bound_supported=supports_workgroup_bound(dev))
    end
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
