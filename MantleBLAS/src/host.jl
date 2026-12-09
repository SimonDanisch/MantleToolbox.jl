# ── host side ────────────────────────────────────────────────────────────────

contiguous(rs, cs) = rs == 1 ? :r : cs == 1 ? :k : :none

function checkdims(C, A, B)
    M, K = size(A); N = size(B, 2)
    size(B, 1) == K && size(C) == (M, N) || throw(DimensionMismatch(
        "GEMM needs A[M,K], B[K,N], C[M,N]; got $(size(A)), $(size(B)), $(size(C))"))
    return M, N, K
end

"""Whether 16-byte loads along an operand's unit-stride dimension stay aligned: base
16-byte aligned, zero-based offset and the other stride multiples of the chunk."""
function wideok(x, (unit, other))
    V = 16 ÷ sizeof(eltype(x[1]))
    unit == 1 && (x[2] - 1) % V == 0 && other % V == 0 && Mantle.basealignment(x[1]) >= 16
end

# Shape constants improve address generation for this packed matrix tile.
# Keep runtime shapes for other atoms, epilogues and operand layouts.
specializeshape(cfg, caps, ::Type{Tc}, layouts) where {Tc} =
    Tc === Float16 && caps.subgroup >= 64 && atomof(cfg) === Coop &&
    isexact(cfg) && bm(cfg) == bn(cfg) == 128 && bk(cfg) == 32 &&
    params(cfg).ST == 1 && packed_staging(cfg) && !prefetch_staging(cfg) && layouts == (:r,:k)

"""
    launch(cfg, C, A, B; α=1, β=0, bias=nothing, epi=identity) -> KernelLaunch

`C = epi.(α * A * B + β * C .+ bias)` with config `cfg`. Operand offsets and strides
from `gemmstrides`; `EXACT` configs require exact tiles (checked here). `static=true`
compiles the kernel for this shape and these strides. By default, use shape constants
for measured packed matrix tiles; `static=false` always keeps runtime shapes.
`workgroup_bound` optionally sets a compiler maximum for this kernel only;
`nothing` keeps backend compiler defaults and does not change launch geometry.
"""
@inline function launch(cfg::Type{<:Config}, C, A, B; α = 1f0, β = 0f0, bias = nothing, epi = identity,
                static::Union{Nothing,Bool} = nothing, splits::Int = 1, partials = nothing,
                workgroup_bound::Union{Nothing,Int} = nothing)
    launch_configuration(cfg,C,A,B,Val(false),smem_bytes(cfg);
        α,β,bias,epi,static,splits,partials,workgroup_bound)
end

# Both launch paths share shape, datatype, workgroup, split and argument checks.
# A validated mapped plan supplies its own shared extent and masked epilogue;
# the Config path retains its affine matrix-load/storage restrictions.
function launch_configuration(cfg::Type{<:Config}, C, A, B, ::Val{Mapped}, shared_bytes;
                α = 1f0, β = 0f0, bias = nothing, epi = identity,
                static::Union{Nothing,Bool} = nothing, splits::Int = 1, partials = nothing,
                workgroup_bound::Union{Nothing,Int} = nothing) where Mapped
    p = params(cfg)
    a = gemmstrides(A); b = gemmstrides(B); c = gemmstrides(C)
    M, N, K = checkdims(C, A, B)
    splits >= 1 || throw(ArgumentError("splits must be positive"))
    I = p.I
    la = contiguous(a[3], a[4]); lb = contiguous(b[4], b[3])   # B's rows are n: stride b[4]
    la === :none && (la = :r); lb === :none && (lb = :k)
    if p.EXACT
        (M % bm(cfg) == 0 && N % bn(cfg) == 0 && K % bk(cfg) == 0) ||
            throw(ArgumentError("$(M)x$(N)x$(K) does not tile exactly by $(bm(cfg))x$(bn(cfg))x$(bk(cfg))"))
    end
    !Mapped && p.AT <: Cooperative && p.EXACT && !iszero(β) &&
        throw(ArgumentError("an exact cooperative-matrix config does not read C (β = $β)"))
    !Mapped && p.AT <: Cooperative && p.EXACT && !wideok(c, (c[3], c[4])) && splits == 1 &&
        throw(ArgumentError("an exact cooperative-matrix config requires unit row stride and 16-byte aligned columns in C"))
    dev = Mantle.Device(Mantle.KernelAbstractions.get_backend(c[1]))
    caps = Mantle.caps(dev)
    supported(p.AT, caps, eltype(A), eltype(B)) || throw(ArgumentError("unsupported matrix instruction $(p.AT)"))
    if Mapped
        (p.ST == 1 || (p.ST == 2 && p.EXACT)) || throw(ArgumentError("invalid GEMM staging configuration"))
        eltype(C) in (Float16,Float32) || throw(ArgumentError("mapped matrix output must be Float16 or Float32"))
    else
        legal(cfg, eltype(A); wide=false) && legal(cfg, eltype(B); wide=false) ||
            throw(ArgumentError("invalid GEMM staging configuration"))
    end
    shared_bytes <= caps.sharedbudget && wgsize(cfg) <= caps.workgrouplimit ||
        throw(ArgumentError("GEMM configuration exceeds the device's shared-memory or workgroup limit"))
    # A 16-byte vector also lies wholly inside or wholly past the operand's extent along it,
    # as CUTLASS requires the problem's extents to be multiples of an operand's access width
    # (`GemmUniversal::can_implement`): the guarded blocks then test and shift whole vectors.
    # An exact tile divides the extent anyway.
    va = la === vecdim(cfg, Val(:A)) && staginglegal(cfg, :A, 16 ÷ sizeof(eltype(A))) &&
         wideok(a, la === :r ? (a[3], a[4]) : (a[4], a[3])) && (la === :r ? M : K) % (16 ÷ sizeof(eltype(A))) == 0
    vb = lb === vecdim(cfg, Val(:B)) && staginglegal(cfg, :B, 16 ÷ sizeof(eltype(B))) &&
         wideok(b, lb === :r ? (b[4], b[3]) : (b[3], b[4])) && (lb === :r ? N : K) % (16 ÷ sizeof(eltype(B))) == 0
    # 16-byte copies address an operand from one uniform base where its tile rows over
    # the whole K extent stay within 32-bit byte offsets (A: rows m; B: rows n).
    ua = va && uniform_offsets_fit(bm(cfg), K, (a[3], a[4]), sizeof(eltype(A)))
    ub = vb && uniform_offsets_fit(bn(cfg), K, (b[4], b[3]), sizeof(eltype(B)))
    nblk = cld(M, bm(cfg)) * cld(N, bn(cfg))
    # split K into `splits` ranges of whole K blocks, each into its own fp32 plane of
    # `partials` (M x N x splits); `reduce` sums them into C with the epilogue
    ksplit = splits == 1 ? K : cld(cld(K, bk(cfg)), splits) * bk(cfg)
    if splits > 1
        p.ST == 1 || throw(ArgumentError("split K runs single-buffered configs"))
        size(partials) == (M, N, splits) && eltype(partials) === Float32 ||
            throw(ArgumentError("split K needs Float32 partials of size $((M, N, splits))"))
        C = partials; c = (partials, 1, 1, M)      # dense planes, element (i, j, s) at 1 + i + j*M + s*M*N
        α, β, bias, epi = 1f0, 0f0, nothing, identity
    end
    # Stores inside C, and into a split's plane, index the output in `I` (`store_expr`).
    plan_address_legal(I, size(C), c[2], splits == 1 ? (c[3], c[4]) : (c[3], c[4], M * N), 1) ||
        throw(ArgumentError("the output's elements exceed the kernel index type $I"))
    # A guarded tile's bounded loads and stores take byte offsets from a block's or the output
    # tile's origin, 32-bit where the host proves them so.
    offsets = bounded_offsets(cfg, (M, N, K), a, b, c, eltype(A), eltype(B), eltype(C))
    static === nothing && (static = va && vb && specializeshape(cfg, caps, eltype(C), (la,lb)))
    so = !Mapped && shared_output(cfg, eltype(C), wideok(c, (c[3], c[4])), K)
    # gemmstrides' offsets are 1-based: element (i, j), from 0, at base[o + i*rs + j*cs]
    # `static`: the shape and strides as `Val`s, one kernel per shape (`shape_bindings`)
    shape = (M, N, K, c[2], c[3], c[4], a[2], a[3], a[4], b[2], b[3], b[4],
             ksplit, splits == 1 ? 0 : M * N)
    divisors = grid_divisors(cfg, M, N, splits)
    args = (c[1], a[1], b[1], bias, epi, Val(la), Val(lb), Val(va), Val(vb), Val(so), Val(splits > 1),
            static ? map(x -> Val(I(x)), (shape..., divisors...)) :
                     (map(I, shape)..., map(x -> Mantle.FastDiv32(I(x)), divisors)...),
            epilogue_scale(Float32(α)), Float32(β))
    kern = config_kernel(cfg, ua, ub, address_index_type(dev), offsets)
    return KernelLaunch(kern, args, splits * nblk * wgsize(cfg), wgsize(cfg); workgroup_bound)
end

# The tile mapping's run-time divisors (`grid_tile`): `tiles` output tiles per split, `rows`
# tiles per group of G column blocks, and the last group's width `tail`, in 1:G. The kernel
# divides grid indices, below `splits * tiles`, by them with `griddivrem`, exact for
# dividends and divisors up to typemax(Int32) (`I` converts the divisors, checked). An
# empty grid runs no workgroup, and its divisors are 1.
function grid_divisors(cfg, M, N, splits)
    G = params(cfg).G
    nbm = cld(M, bm(cfg)); nbn = cld(N, bn(cfg))
    Int128(splits) * nbm * nbn <= typemax(Int32) || throw(ArgumentError(
        "$(splits) splits of $(nbm)x$(nbn) tiles exceed typemax(Int32) workgroups"))
    return map(x -> max(x, 1), (nbm * nbn, G * nbm, nbn - G * (cld(nbn, G) - 1)))
end

"""
    bounded_offsets(cfg, (M, N, K), a, b, c, Ta, Tb, Tc) -> Tuple{UA,UB,UC}

The [`bounded_offset_type`](@ref)s of a launch's guarded copies of A and of B, an R x BK
block each, and of C's BM x BN edge tiles (`gemmstrides` tuples `a`, `b`, `c`), from the
part of each inside its operand, as a tuple type. An exact configuration has no bounded
accesses.
"""
bounded_offsets(cfg, (M, N, K), a, b, c, Ta, Tb, Tc) = isexact(cfg) ? Tuple{UInt32,UInt32,UInt32} :
    Tuple{bounded_offset_type(min(bm(cfg), M), min(bk(cfg), K), (a[3], a[4]), sizeof(Ta)),
          bounded_offset_type(min(bn(cfg), N), min(bk(cfg), K), (b[4], b[3]), sizeof(Tb)),
          bounded_offset_type(min(bm(cfg), M), min(bn(cfg), N), (c[3], c[4]), sizeof(Tc))}

# Literal branches keep the four kernel types of 32-bit bounded offsets inferable (see
# `plan_flag`); a launch with 64-bit ones builds its kernel type at run time.
@inline function config_kernel(cfg, ua::Bool, ub::Bool, ::Type{AI}, ::Type{BO}) where {AI,BO}
    BO === Tuple{UInt32,UInt32,UInt32} || return GemmKernel{cfg,ua,ub,AI,BO}()
    O = Tuple{UInt32,UInt32,UInt32}
    ua ? (ub ? GemmKernel{cfg,true,true,AI,O}() : GemmKernel{cfg,true,false,AI,O}()) :
         (ub ? GemmKernel{cfg,false,true,AI,O}() : GemmKernel{cfg,false,false,AI,O}())
end

"""`C = epi.(α * Σ_s P[:, :, s] + β * C .+ bias)`: the end of a split-K product. `rows`
is C's row count M as a divisor."""
function splitk_reduce!(C, P, bias, epi, rows::Mantle.FastDiv32, N::Int32, S::Int32, co, cr, cc, α::Float32, β::Float32)
    M = rows.d % Int32
    idx = (KI.get_global_id().x - 1) % Int32
    if idx < M * N
        j, i = griddivrem(idx, rows)
        v = 0f0
        s = Int32(0)
        while s < S
            @inbounds v += P[idx + s * M * N + Int32(1)]
            s += Int32(1)
        end
        ci = co + i * cr + j * cc
        @inbounds C[ci] = outval(C, ci, v, α, β, bias, i, epi)
    end
    return nothing
end

"""The launch summing a split-K product's `partials` into `C`."""
function reduce_launch(C, partials; α = 1f0, β = 0f0, bias = nothing, epi = identity)
    M, N, S = size(partials)
    c = gemmstrides(C)
    # The kernel's Int32 indices, the element below M * N it divides by M included, run
    # over all planes; an empty C runs no workgroup.
    Int128(M) * N * S <= typemax(Int32) || throw(ArgumentError("split partials of $(M)x$(N)x$(S) exceed 32-bit indices"))
    args = (c[1], partials, bias, epi, Mantle.FastDiv32(Int32(max(M, 1))), Int32(N), Int32(S), Int32(c[2]), Int32(c[3]), Int32(c[4]), Float32(α), Float32(β))
    return KernelLaunch(splitk_reduce!, args, M * N, 256)
end
