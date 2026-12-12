# ── per-atom fragment code ───────────────────────────────────────────────────

# Each returns an expression; `i`/`j` are the atom's index within the subgroup, `kt` the
# atom step within the K block, `oA`/`oB` the shared buffer's offset. Names: fragments
# `a_i`, `b_j`, accumulator `c_i_j`. Tuples are spelled out: a generated body may not
# hold closures.
# `P` is the plan: an opaque fragment or a register tile reads its operand's affine
# shared tile ([`smem_ld`](@ref), [`vecdim`](@ref)).
function zero_expr(::Type{<:OuterProduct{TM,TN}}, tile) where {TM,TN}
    :(c_i_j = $(Expr(:tuple, ntuple(_ -> 0f0, TM * TN)...)))
end

# A register tile's update, one expression per accumulator element `(t, u)` (A's row `t`,
# B's column `u`). An `ntuple` closure would leave inlining it, and with it whether the
# fragments stay in registers, to the backend's inline cost model: CUDA.jl's foreign-call
# `muladd` put the FMA closure over Julia's threshold (test/register_tiles.jl).
register_update(::Type{<:OuterProduct{TM,TN}}, element) where {TM,TN} =
    :(c_i_j = $(Expr(:tuple, [element(t, u, (u - 1) * TM + t) for u in 1:TN for t in 1:TM]...)))

function load_a_expr(::Type{AT}, P) where {TM,TN,AT<:OuterProduct{TM,TN}}
    vecdim(P, :A) === :r || throw(UnsupportedPlan("a register tile reads shared vectors along its rows"))
    LD = smem_ld(P, :A); I = params(plan_tile(P)).I
    rows = [:((@inbounds sA[oA + $I(1) + (am + $I((i - 1) * $(atom_m(AT))) + lr * $I($TM)) ÷ $I(4) +
                          $I($(div(t - 1, 4))) + $I(kt - 1) * $I($LD)])[$(mod(t - 1, 4) + 1)]) for t in 1:TM]
    :(a_i = $(Expr(:tuple, rows...)))
end
function load_b_expr(::Type{AT}, P) where {TM,TN,AT<:OuterProduct{TM,TN}}
    vecdim(P, :B) === :r || throw(UnsupportedPlan("a register tile reads shared vectors along its columns"))
    LD = smem_ld(P, :B); I = params(plan_tile(P)).I
    cols = [:((@inbounds sB[oB + $I(1) + (an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN)) ÷ $I(4) +
                          $I($(div(u - 1, 4))) + $I(kt - 1) * $I($LD)])[$(mod(u - 1, 4) + 1)]) for u in 1:TN]
    :(b_j = $(Expr(:tuple, cols...)))
end
mma_expr(::Type{AT}) where {AT<:OuterProduct} =
    register_update(AT, (t, u, q) -> :(muladd(a_i[$t].value, b_j[$u].value, c_i_j[$q])))

function zero_expr(::Type{Cooperative{M,N,K}}, tile) where {M,N,K}
    :(c_i_j = zero(AcceleratedMatrix{Float32,$M,$N,Accumulator}))
end
# An opaque fragment of an affine shared tile: column-major where the tile's minor
# dimension is the fragment's rows, row-major (`Val(true)`) where it is K.
function load_a_expr(::Type{Cooperative{M,N,K}}, P) where {M,N,K}
    LD = smem_ld(P, :A); tile = plan_tile(P); I = params(tile).I; sw = sharedwidth(P)
    vecdim(P, :A) === :k && return :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) * $I($LD) +
        $I((kt - 1) * $(K ÷ sw)), $I($LD), Val(true)))
    :(a_i = AcceleratedMatrix{Float16,$M,$K,MatrixA}(
        sA, oA + $I(1) + (am + $I((i - 1) * $M)) ÷ $I($sw) + $I((kt - 1) * $(K * LD)), $I($LD)))
end
function load_b_expr(::Type{Cooperative{M,N,K}}, P) where {M,N,K}
    LD = smem_ld(P, :B); tile = plan_tile(P); I = params(tile).I; sw = sharedwidth(P)
    vecdim(P, :B) === :r && return :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + (an + $I((j - 1) * $N)) ÷ $I($sw) +
        $I((kt - 1) * $(K * LD)), $I($LD), Val(true)))
    :(b_j = AcceleratedMatrix{Float16,$K,$N,MatrixB}(
        sB, oB + $I(1) + $I((kt - 1) * $(K ÷ sw)) + (an + $I((j - 1) * $N)) * $I($LD), $I($LD)))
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

# Let graph access inference see that an overwrite never reads its output.
struct ZeroBeta end
@inline Base.iszero(::ZeroBeta) = true
epilogue_beta(β::Float32) = iszero(β) ? ZeroBeta() : β

# Epilogue of one output element: alpha, beta, row bias, conversion, then `epi`.
@inline function store_fragment!(C, off, ld, c::AcceleratedMatrix{Float32,M,N,Accumulator}, epi::F) where {M,N,F}
    m = convert(AcceleratedMatrix{eltype(C),M,N,Accumulator}, c)
    if F !== typeof(identity)
        n = coopmat_length(AcceleratedMatrix{eltype(C),M,N,Accumulator})
        for i in Int32(0):(n - Int32(1))
            m = coopmat_setcomp(m, i, eltype(C)(epi(coopmat_getcomp(m, i))))
        end
    end
    copyto!(pointer(C), off, ld, m)
    return nothing
end

"""The index of output element `(i, j)` (from 0) into a bias along C's dimension `D`:
dimension 1 a bias per row (`gemm!`), 2 a bias per column (a convolution's per output
channel). `biasdim` names it in every epilogue."""
@inline bias_index(::Val{1}, i, j) = i
@inline bias_index(::Val{2}, i, j) = j

"""The bias of an `M x N` accumulator fragment at output row `i`, column `j` (from 0), of
type `F`: a load with stride zero down the rows of a per-row bias, along the columns
(row-major) of a per-column one."""
@inline bias_fragment(::Val{1}, ::Type{F}, bp, i, j) where {F} = F(bp, Int(i) + 1, 0)
@inline bias_fragment(::Val{2}, ::Type{F}, bp, i, j) where {F} = F(bp, Int(j) + 1, 0, Val(true))

# One output element: alpha, beta, bias element `i` ([`bias_index`](@ref)), conversion, then `epi`.
@inline function outval(C, ci, v::Float32, α, β, bias, i, epi)
    v = v * α
    iszero(β) || (v = muladd(Float32(@inbounds C[ci]), β, v))
    bias === nothing || (v += Float32(@inbounds bias[i + 1]))
    return epi(eltype(C)(v))
end

"""
    epilogue_expr(P, SO, AI, U; vector = false)

The tile's output: each accumulator fragment `c_i_j` stored by its atom's `store_expr`, or
through the shared staging tiles (`SO`, [`shared_store_expr`](@ref)), as the output's
[`GlobalStore`](@ref) atom ([`output_store`](@ref)) says. `AI` is the type of full-array
address arithmetic, `U` the [`bounded_offset_type`](@ref) of an edge tile's stores.
"""
function epilogue_expr(P, SO, AI, U; vector = false)
    tile = plan_tile(P); p = params(tile)
    fragments(ex) = quote
        Base.Cartesian.@nexprs $(p.STN) j -> Base.Cartesian.@nexprs $(p.STM) i -> begin
            $ex
        end
    end
    shared_matrix_operands(P) && return matrix_scratch_epilogue(p.AT, tile, fragments, vector)
    SO && return fragments(shared_store_expr(P))
    output_epilogue(atom_bounds(output_store(tile)), p.AT, tile, AI, U, fragments)
end

"The epilogue's store atom: one output element per store, guarded where the tile is inexact."
output_store(tile) = GlobalStore(1; bounds = copy_bounds(isexact(tile)))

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
(CUTLASS's `is_source_needed`, Tensile's beta and no-beta stores). `index` is the element's
bias index ([`bias_index`](@ref)) and `extent` the bias's length: an element past C reads
the bias's last element; its store is dropped."""
@inline function edgeval(v::Float32, α, prior, β, bias, index, extent, epi, ::Type{T}) where {T}
    v = v * α
    prior === nothing || (v = muladd(Float32(prior), β, v))
    bias === nothing || (v += Float32(@inbounds bias[min(index, extent - one(extent)) + one(extent)]))
    return T(epi(T(v)))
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
function edge_store_expr(::Type{AT}, cfg, AI, U, fragments) where {TM,TN,AT<:OuterProduct{TM,TN}}
    p = params(cfg); I = p.I
    stores(prior) = fragments(quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            r = am + $I((i - 1) * $(atom_m(AT))) + $(fragment_row(AT, I, :($I(t - 1))))
            c = an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I(u - 1)
            o = ifelse(elem_less((tm + r, tn + c), (M, N)), output_offset(r, c, cr, cc, eltype(C), $U), $(outside(U)))
            Shaders.bounded_store!(cbase, o, climit,
                edgeval(c_i_j[(u - 1) * $TM + t], α, $prior, β, bias, bias_index(biasdim, tm + r, tn + c),
                        bias_index(biasdim, M, N), epi, eltype(C)))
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

"Whether a tile stores its fragments without guards: one whose output lies inside C."
direct_store(::Type{<:OuterProduct}, cfg) = :interior

function store_expr(::Type{AT}, cfg) where {TM,TN,AT<:OuterProduct{TM,TN}}
    p = params(cfg); I = p.I
    quote
        Base.Cartesian.@nexprs $TN u -> Base.Cartesian.@nexprs $TM t -> begin
            q = (u - 1) * $TM + t
            gi = tm + am + $I((i - 1) * $(atom_m(AT))) + $(fragment_row(AT, I, :($I(t - 1))))
            gj = tn + an + $I((j - 1) * $(atom_n(AT))) + lc * $I($TN) + $I(u - 1)
            ci = co + gi * cr + gj * cc
            @inbounds C[ci] = outval(C, ci, c_i_j[q], α, β, bias, bias_index(biasdim, gi, gj), epi)
        end
    end
end

function store_expr(::Type{Cooperative{M,N,K}}, cfg) where {M,N,K}
    p = params(cfg); I = p.I
    quote
        gi0 = tm + am + $I((i - 1) * $M)
        gj0 = tn + an + $I((j - 1) * $N)
        # α A B, then the bias as a stride-0 load along its dimension of the tile
        acc = scale(c_i_j, α)
        bias === nothing || (acc = Mantle.coopmat_add(acc, convert(AcceleratedMatrix{Float32,$M,$N,Accumulator},
            bias_fragment(biasdim, AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}, bp, gi0, gj0))))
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
# stages through shared memory), then the lane's elements `lane + Lq`, consecutive lanes
# down a column: a lane's row is the same in every access, so its row predicate is one per
# fragment and its column predicate one per access.
function edge_store_expr(::Type{Cooperative{M,N,K}}, cfg, AI, U, fragments) where {M,N,K}
    p = params(cfg); I = p.I; L = p.L
    M * N % L == 0 || throw(UnsupportedPlan("an edge fragment's elements must spread over the subgroup's lanes"))
    stores(prior) = fragments(quote
        copyto!(sC, Int(s * $I($(M * N))) + 1, $M, c_i_j)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        Base.Cartesian.@nexprs $(M * N ÷ L) q -> begin
            e = lane + $I($L) * $I(q - 1)
            er, ec = splitidx(e, Val($M))
            r = am + $I((i - 1) * $M) + er; c = an + $I((j - 1) * $N) + ec
            o = ifelse(elem_less((tm + r, tn + c), (M, N)), output_offset(r, c, cr, cc, eltype(C), $U), $(outside(U)))
            Shaders.bounded_store!(cbase, o, climit,
                edgeval((@inbounds sC[s * $I($(M * N)) + e + $I(1)]), α, $prior, β, bias,
                        bias_index(biasdim, tm + r, tn + c), bias_index(biasdim, M, N), epi, eltype(C)))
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

"""Stage the accumulator tile, then have the workgroup stream the elements to storage.
Where the host proved pairs share one aligned word, write the two fp16 results together."""
function matrix_scratch_epilogue(::Type{Cooperative{M,N,K}}, cfg, fragments, packed::Bool) where {M,N,K}
    p = params(cfg); I = p.I; L = p.L
    BM, BN = bm(cfg), bn(cfg)
    width = packed ? 2 : 1
    step = width * wgsize(cfg)
    BM * BN % step == 0 || throw(UnsupportedPlan("an output tile must spread over its workgroup"))
    stage = fragments(quote
        r = am + $I((i - 1) * $M)
        c = an + $I((j - 1) * $N)
        copyto!(sC, Int(r + c * $I($BM)) + 1, $BM, c_i_j)
    end)
    store = packed ? quote
        @inbounds begin
            x = outval(C, ci, sC[e + $I(1)], α, β, bias, bias_index(biasdim, r, c), epi)
            y = outval(C, ci + $I(1), sC[e + $I(2)], α, β, bias, bias_index(biasdim, r + $I(1), c), epi)
        end
        unsafe_store!(Mantle.retype_pointer(UInt32, pointer(C, ci)), packhalves(x, y).value)
    end : quote
        @inbounds C[ci] = outval(C, ci, sC[e + $I(1)], α, β, bias, bias_index(biasdim, r, c), epi)
    end
    quote
        $stage
        KI.barrier(KI.LOCAL_MEM_FENCE)
        Base.Cartesian.@nexprs $(BM * BN ÷ step) q -> begin
            e = tid * $I($width) + $I($step) * $I(q - 1)
            c, r = divrem(e, $I($BM))
            r += tm; c += tn
            if $(p.EXACT) || (r < M && c < N)
                ci = co + r * cr + c * cc
                $store
            end
        end
    end
end

"""Fp32 scratch the epilogue needs, in bytes: one accumulator tile per subgroup for an
inexact cooperative-matrix tile, nothing otherwise."""
scratch_bytes(tile) = (p = params(tile); p.AT <: Cooperative && !p.EXACT ? matrix_scratch_bytes(tile) : 0)
matrix_scratch_bytes(tile) = (p = params(tile); p.WM * p.WN * atom_m(p.AT) * atom_n(p.AT) * sizeof(Float32))

# Large matrix fragments cost many registers to address their scattered global
# stores. Once the main loop finishes, reuse the input tiles for dense fragments
# and let the whole workgroup copy contiguous vectors. No extra shared memory.
function shared_output(P, ::Type{T}, wide, K) where {T}
    tile = plan_tile(P); p = params(tile); AT = p.AT
    AT <: Cooperative || return false
    M, N = atom_m(AT), atom_n(AT)
    T === Float16 && wide && p.EXACT && p.STM == p.STN == 1 &&
        M * N >= 2048 && (M * N >= 4096 || K <= 1024) &&
        M % 8 == 0 && M * N % (8 * wgsize(tile)) == 0 &&
        shared_output_capacity(P) >= M * N ÷ sharedwidth(P)
end
"Storage vectors every buffer of both operands holds, which the shared output may reuse."
shared_output_capacity(P) = plan_buffers(P) * (plan_smem_len(P, :A) + plan_smem_len(P, :B))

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

function shared_store_expr(P)
    tile = plan_tile(P); p = params(tile); I = p.I
    M, N = atom_m(p.AT), atom_n(p.AT)
    nt, ns = wgsize(tile), p.WM * p.WN
    capacity = shared_output_capacity(P)
    width = sharedwidth(P)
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
                        bias_fragment(biasdim, AcceleratedMatrix{eltype(bias),$M,$N,Accumulator}, bp, tm + am, tn + an))))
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
