# ── per-atom fragment code ───────────────────────────────────────────────────

# Each returns an expression; `i`/`j` are the atom's index within the subgroup, `kt` the
# atom step within the K block, `oA`/`oB` the shared buffer's offset. Names: fragments
# `a_i`, `b_j`, accumulator `c_i_j`. Tuples are spelled out: a generated body may not
# hold closures.
function zero_expr(::Type{<:RegisterTile{TM,TN}}, cfg) where {TM,TN}
    :(c_i_j = $(Expr(:tuple, ntuple(_ -> 0f0, TM * TN)...)))
end
function load_a_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :A); I = params(cfg).I; l = shared_layout(cfg, Val(:A))
    rows = [:(@inbounds sA[$(shared_index(l, (:oA, :($I(1))),
                (:((am + $I((i - 1) * $(8TM)) + lr + $I($(8 * (t - 1)))) * $I($LD)), :($I(kt - 1)))))])
            for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{FMA{TM,TN}}, cfg) where {TM,TN}
    LD = smem_ld(cfg, :B); I = params(cfg).I; l = shared_layout(cfg, Val(:B))
    cols = [:(@inbounds sB[$(shared_index(l, (:oB, :($I(1))),
                (:((an + $I((j - 1) * $(8TN)) + lc * $I($TN) + $I($(u - 1))) * $I($LD)), :($I(kt - 1)))))])
            for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
@inline dot4(a::V4f, b::V4f, c::Float32) =
    muladd(a[1].value, b[1].value, muladd(a[2].value, b[2].value,
           muladd(a[3].value, b[3].value, muladd(a[4].value, b[4].value, c))))

# A register tile's update, one expression per accumulator element `(t, u)` (A's row `t`,
# B's column `u`). An `ntuple` closure would leave inlining it, and with it whether the
# fragments stay in registers, to the backend's inline cost model: CUDA.jl's foreign-call
# `muladd` put the FMA closure over Julia's threshold (test/register_tiles.jl).
register_update(::Type{<:RegisterTile{TM,TN}}, element) where {TM,TN} =
    :(c_i_j = $(Expr(:tuple, [element(t, u, (u - 1) * TM + t) for u in 1:TN for t in 1:TM]...)))
mma_expr(::Type{AT}) where {AT<:FMA} =
    register_update(AT, (t, u, q) -> :(dot4(a_i[$t], b_j[$u], c_i_j[$q])))

function load_a_expr(::Type{AT}, cfg) where {TM,TN,AT<:OuterProduct{TM,TN}}
    LD = smem_ld(cfg, :A); I = params(cfg).I; l = shared_layout(cfg, Val(:A))
    rows = [:((@inbounds sA[$(shared_index(l, (:oA, :($I(1))), (:((am + $I((i - 1) * $(atom_m(AT))) + lr * $I($TM)) ÷ $I(4)),
                          :($I($(div(t - 1, 4)))), :($I(kt - 1) * $I($LD)))))])[$(mod(t - 1, 4) + 1)]) for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{AT}, cfg) where {TM,TN,AT<:OuterProduct{TM,TN}}
    LD = smem_ld(cfg, :B); I = params(cfg).I; l = shared_layout(cfg, Val(:B))
    cols = [:((@inbounds sB[$(shared_index(l, (:oB, :($I(1))), (:((an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN)) ÷ $I(4)),
                          :($I($(div(u - 1, 4)))), :($I(kt - 1) * $I($LD)))))])[$(mod(u - 1, 4) + 1)]) for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
mma_expr(::Type{AT}) where {AT<:OuterProduct} =
    register_update(AT, (t, u, q) -> :(muladd(a_i[$t].value, b_j[$u].value, c_i_j[$q])))

function zero_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    :(c_i_j = zero(AcceleratedMatrix{Float32,$M,$N,Accumulator}))
end
function load_a_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :A); I = params(cfg).I
    vecdim(cfg, Val(:A)) === :k && return :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) * $I($LD) +
        $I((kt - 1) * $(K ÷ sharedwidth(cfg))), $I($LD), Val(true)))
    :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) ÷ $I($(sharedwidth(cfg))) + $I((kt - 1) * $(K * LD)), $I($LD)))
end
function load_b_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    LD = smem_ld(cfg, :B); I = params(cfg).I
    vecdim(cfg, Val(:B)) === :r && return :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + (an + $I((j - 1) * $N)) ÷ $I($(sharedwidth(cfg))) +
        $I((kt - 1) * $(K * LD)), $I($LD), Val(true)))
    :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + $I((kt - 1) * $(K ÷ sharedwidth(cfg))) + (an + $I((j - 1) * $N)) * $I($LD), $I($LD)))
end
mma_expr(::Type{<:Cooperative}) = :(c_i_j = muladd(a_i, b_j, c_i_j))

"Scale an accumulator without spilling it for component indexing."
@inline function scale(c::AcceleratedMatrix{Float32,M,N,Accumulator}, α::Float32) where {M,N}
    return Mantle.coopmat_mul(c, α)
end

"""The launch's α when it is exactly one (the default and every split-K product): the
epilogue then multiplies by nothing. Its multiplies were 1% of the K32 reference plan
at 4096x4096x256 on gfx1151, where the epilogue is a large part of each tile's work."""
struct UnitScale end
@inline scale(c::AcceleratedMatrix{Float32,M,N,Accumulator}, ::UnitScale) where {M,N} = c
@inline Base.:*(v::Float32, ::UnitScale) = v
epilogue_scale(α::Float32) = α == 1f0 ? UnitScale() : α

# Epilogue of one output element: alpha, beta, row bias, conversion, then `epi`.
@inline function store_fragment!(C, off, ld, c::AcceleratedMatrix{Float32,M,N,Accumulator}, epi::F) where {M,N,F}
    m = convert(AcceleratedMatrix{eltype(C),M,N,Accumulator}, c)
    if F !== typeof(identity)
        n = coopmat_length(AcceleratedMatrix{eltype(C),M,N,Accumulator})
        for i in Int32(0):(n - Int32(1))
            m = coopmat_setcomp(m, i, epi(coopmat_getcomp(m, i)))
        end
    end
    copyto!(pointer(C), off, ld, m)
    return nothing
end

@inline function outval(C, ci, v::Float32, α, β, bias, i, epi)
    v = v * α
    iszero(β) || (v = muladd(Float32(@inbounds C[ci]), β, v))
    bias === nothing || (v += Float32(@inbounds bias[i + 1]))
    return epi(eltype(C)(v))
end

"""
    epilogue_expr(cfg, SO, AI, U)

The tile's output: each accumulator fragment `c_i_j` stored by its atom's `store_expr`, or
through the shared staging tiles (`SO`, [`shared_store_expr`](@ref)), as the output's
[`GlobalStore`](@ref) atom ([`output_store`](@ref)) says. `AI` is the type of full-array
address arithmetic, `U` the [`bounded_offset_type`](@ref) of an edge tile's stores.
"""
function epilogue_expr(cfg, SO, AI, U)
    p = params(cfg)
    fragments(ex) = quote
        Base.Cartesian.@nexprs $(p.STN) j -> Base.Cartesian.@nexprs $(p.STM) i -> begin
            $ex
        end
    end
    SO && return fragments(shared_store_expr(cfg))
    output_epilogue(atom_bounds(output_store(cfg)), p.AT, cfg, AI, U, fragments)
end

"The epilogue's store atom: one output element per store, guarded where the config is inexact."
output_store(cfg) = GlobalStore(1; bounds = copy_bounds(params(cfg).EXACT))

output_epilogue(::Unguarded, AT, cfg, AI, U, fragments) = fragments(store_expr(AT, cfg))
# One uniform choice per tile, as Tensile's `checkIsEdge` branches once between its full
# and edge tile stores (KernelWriterAssembly.py): a tile its atom can store directly
# ([`direct_store`](@ref)) takes the same stores as an exact config, any other tile
# [`edge_store_expr`](@ref)'s.
output_epilogue(::Guarded, AT, cfg, AI, U, fragments) = quote
    if $(direct_store(AT, cfg))
        $(fragments(store_expr(AT, cfg)))
    else
        $(edge_store_expr(AT, cfg, AI, U, fragments))
    end
end

# The tile at C's edge as one bounded region: from the tile's origin (tm, tn), an element
# of C, to C's last element (residue_limit), a limit of the host's offset type `U`.
output_tile(AI, U) = quote
    cbase = pointer(C, $AI(co) + $AI(tm) * $AI(cr) + $AI(tn) * $AI(cc))
    climit = residue_limit($AI(M - tm), $AI(N - tn), $AI(cr), $AI(cc), sizeof(eltype(C)), $U)
end

"""The byte offset of tile element `(r, c)` from the tile's origin, of the host's
[`bounded_offset_type`](@ref) `U`: exact for every element inside C."""
@inline output_offset(r, c, cr, cc, ::Type{T}, ::Type{U}) where {T,U<:Unsigned} =
    ((r % U) * (cr % U) + (c % U) * (cc % U)) * U(sizeof(T))

"""The output value of an edge tile's element: `v α + prior β + bias`, converted, through
`epi`. `prior` is `nothing` where β is zero: the edge epilogue tests β once per tile
(CUTLASS's `is_source_needed`, Tensile's beta and no-beta stores). A row past C reads the
bias of C's last row; its store is dropped."""
@inline function edgeval(v::Float32, α, prior, β, bias, row, M, epi, ::Type{T}) where {T}
    v = v * α
    prior === nothing || (v = muladd(Float32(prior), β, v))
    bias === nothing || (v += Float32(@inbounds bias[min(row, M - one(M)) + one(M)]))
    return epi(T(v))
end

"""
    edge_store_expr(AT, cfg, AI, U, fragments)

The stores of a tile at C's edge: one `Shaders.bounded_store!` per output access, C's
elements prior to it a `Shaders.bounded_load` where β is not zero, each access's predicate
`elem_less` of its coordinate and C's extents folded into its offset. That is CUTLASS's
epilogue (default_epilogue.hpp: a predicate per access, the residue once per tile; the
predicated output iterator's masks) and Tensile's edge stores (an offset past the buffer
where the element is outside, `edgeProtectCode`/`emitLdChange`), unrolled like both.
"""
function edge_store_expr end

# The fragment's lane rows (`fragment_row`, from 0) and columns, one access each.
function edge_store_expr(::Type{AT}, cfg, AI, U, fragments) where {TM,TN,AT<:RegisterTile{TM,TN}}
    p = params(cfg); I = p.I
    stores(prior) = fragments(quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            r = am + $I((i - 1) * $(atom_m(AT))) + $(fragment_row(AT, I, :($I(t - 1))))
            c = an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I(u - 1)
            o = ifelse(elem_less((tm + r, tn + c), (M, N)), output_offset(r, c, cr, cc, eltype(C), $U), $(outside(U)))
            Shaders.bounded_store!(cbase, o, climit,
                edgeval(c_i_j[(u - 1) * $TM + t], α, $prior, β, bias, tm + r, M, epi, eltype(C)))
        end
    end)
    quote
        $(output_tile(AI, U))
        if iszero(β)
            $(stores(nothing))
        else
            $(stores(:(Shaders.bounded_load(eltype(C), cbase, o, climit))))
        end
    end
end

# The tile row of element `t` (from 0) of a register-tile fragment's lane rows.
fragment_row(::Type{<:OuterProduct{TM}}, I, t) where {TM} = :(lr * $I($TM) + $t)
fragment_row(::Type{<:FMA}, I, t) = :(lr + $I(8) * $t)

"Whether a tile stores its fragments without guards: one whose output lies inside C."
direct_store(::Type{<:RegisterTile}, cfg) = :interior

function store_expr(::Type{AT}, cfg) where {TM,TN,AT<:RegisterTile{TM,TN}}
    p = params(cfg); I = p.I
    quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            q = (u - 1) * $TM + t
            gi = tm + am + $I((i - 1) * $(atom_m(AT))) + $(fragment_row(AT, I, :($I(t - 1))))
            gj = tn + an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I(u - 1)
            ci = co + gi * cr + gj * cc
            @inbounds C[ci] = outval(C, ci, c_i_j[q], α, β, bias, gi, epi)
        end
    end
end

function store_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    p = params(cfg); I = p.I
    quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        # α A B, then the bias as a stride-0 load down the tile's rows
        acc = scale(c_i_j, α)
        bias === nothing || (acc = Mantle.coopmat_add(acc, convert(AcceleratedMatrix{Float32,$M,$N,Accumulator}, AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}(bp, Int(gi0) + 1, 0))))
        store_fragment!(C, Int(co + gi0 + gj0 * cc), Int(cc), acc, epi)
    end
end

# A matrix store needs an interior tile that need not read C, with unit row stride and
# aligned columns, even where scalar stores would be legal (an offset view or an odd row
# count). Every term is uniform.
direct_store(::Type{<:Cooperative}, cfg) = (I = params(cfg).I; quote
    interior & iszero(β) & (cr == $I(1)) &
        ((co - $I(1)) % $I(16 ÷ sizeof(eltype(C))) == $I(0)) & (cc % $I(16 ÷ sizeof(eltype(C))) == $I(0))
end)

# Each fragment through its subgroup's M x N scratch (the warp tile CUTLASS's epilogue
# stages through shared memory), then the lane's elements `lane + 32q`, consecutive lanes
# down a column: a lane's row is the same in every access, so its row predicate is one per
# fragment and its column predicate one per access.
function edge_store_expr(::Type{Cooperative{M,N,K}}, cfg, AI, U, fragments) where {M,N,K}
    p = params(cfg); I = p.I
    stores(prior) = fragments(quote
        copyto!(sC, Int(s * $I($(M * N))) + 1, $M, c_i_j)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        Base.Cartesian.@nexprs $(M * N ÷ 32) q -> begin
            e = lane + $I(32) * $I(q - 1)
            er, ec = splitidx(e, Val($M))
            r = am + $I((i - 1) * $M) + er; c = an + $I((j - 1) * $N) + ec
            o = ifelse(elem_less((tm + r, tn + c), (M, N)), output_offset(r, c, cr, cc, eltype(C), $U), $(outside(U)))
            Shaders.bounded_store!(cbase, o, climit,
                edgeval((@inbounds sC[s * $I($(M * N)) + e + $I(1)]), α, $prior, β, bias, tm + r, M, epi, eltype(C)))
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
    end)
    quote
        $(output_tile(AI, U))
        if iszero(β)
            $(stores(nothing))
        else
            $(stores(:(Shaders.bounded_load(eltype(C), cbase, o, climit))))
        end
    end
end

"""Fp32 scratch the epilogue needs, in bytes: one accumulator tile per subgroup for an
inexact cooperative-matrix config, nothing otherwise."""
scratch_bytes(cfg) = (p = params(cfg); p.AT <: Cooperative && !p.EXACT ? p.WM * p.WN * atom_m(p.AT) * atom_n(p.AT) * 4 : 0)

# Large matrix fragments cost many registers to address their scattered global
# stores. Once the main loop finishes, reuse the input tiles for dense fragments
# and let the whole workgroup copy contiguous vectors. No extra shared memory.
function shared_output(cfg, ::Type{T}, wide, K) where {T}
    p = params(cfg); AT = p.AT
    AT <: Cooperative || return false
    M, N = atom_m(AT), atom_n(AT)
    T === Float16 && wide && p.EXACT && p.STM == p.STN == 1 &&
        M * N >= 2048 && (M * N >= 4096 || K <= 1024) &&
        M % 8 == 0 && M * N % (8 * wgsize(cfg)) == 0 &&
        p.ST * (smem_len(cfg, :A) + smem_len(cfg, :B)) >= M * N ÷ sharedwidth(cfg)
end

@inline store16!(p::Ptr, v::U4) = Core.Intrinsics.pointerset(reinterpret(Ptr{U4}, p), v, 1, 16)
@inline store16!(p::Core.LLVMPtr, v::U4) = unsafe_store!(Mantle.retype_pointer(U4, p), v, 1, Val(16))
@inline store16!(p, v::U4) = unsafe_store!(Mantle.retype_pointer(U4, p), v)
@inline epivec(epi, v::V4h) = ntuple(i -> VecElement(Float16(epi(v[i].value))), Val(4))
@inline function store_half8!(C, ci, a::V4h, b::V4h, epi)
    a, b = epivec(epi, a), epivec(epi, b)
    v = Base.llvmcall("""
        %a = bitcast <4 x half> %0 to <2 x i32>
        %b = bitcast <4 x half> %1 to <2 x i32>
        %v = shufflevector <2 x i32> %a, <2 x i32> %b, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
        ret <4 x i32> %v
        """, U4, Tuple{V4h,V4h}, a, b)
    store16!(pointer(C, ci), v)
    return nothing
end

function shared_store_expr(cfg)
    p = params(cfg); I = p.I
    M, N = atom_m(p.AT), atom_n(p.AT)
    nt, ns = wgsize(cfg), p.WM * p.WN
    capacity = p.ST * (smem_len(cfg, :A) + smem_len(cfg, :B))
    width = sharedwidth(cfg)
    batch = maximum(b for b in 1:ns if ns % b == 0 && b * (M * N ÷ width) <= capacity)
    store = width == 8 ? quote
        @inbounds halves = vectors(Float16, sA[v + $I(1)])
        store_half8!(C, ci, halves[1], halves[2], epi)
    end : :(@inbounds store_half8!(C, ci, sA[v + $I(1)], sA[v + $I(2)], epi))
    quote
        for sw in $I(0):$I($(ns ÷ batch - 1))
            KI.barrier(KI.LOCAL_MEM_FENCE)
            if s ÷ $I($batch) == sw
                acc = scale(c_i_j, α)
                bias === nothing || (acc = Mantle.coopmat_add(acc,
                    convert(AcceleratedMatrix{Float32,$M,$N,Accumulator},
                        AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}(bp, Int(tm + am) + 1, 0))))
                copyto!(sA, $I(1) + (s % $I($batch)) * $I($(M * N ÷ width)), $I($(M ÷ width)),
                    convert(AcceleratedMatrix{Float16,$M,$N,Accumulator}, acc))
            end
            KI.barrier(KI.LOCAL_MEM_FENCE)
            for q in $I(0):$I($(batch * M * N ÷ (nt * 8) - 1))
                x = tid * $I(8) + q * $I($(nt * 8))
                ri, cj = x % $I($M), (x % $I($(M * N))) ÷ $I($M)
                sg = sw * $I($batch) + x ÷ $I($(M * N))
                gi = tm + (sg % $I($(p.WM))) * $I($M) + ri
                gj = tn + (sg ÷ $I($(p.WM))) * $I($N) + cj
                ci = co + gi + gj * cc
                v = x ÷ $I($width)
                $store
            end
        end
    end
end
