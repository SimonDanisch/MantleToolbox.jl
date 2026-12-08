# ── source addressing of global copies ───────────────────────────────────────

"""
How a lowered global copy addresses its operand. With `UniformBase{AI}` every copy reads
`base + offset`: `base` points at the workgroup's operand tile (plus the copy's uniform
repetition delta), uniform and fixed for the whole K loop, and `offset` is a per-lane
UInt32 byte offset that also carries the K advance, widened only at the pointer addition.
That is the vendor kernels' scalar base with 32-bit vector offsets, so a backend can
address with one uniform register pair. It is legal for a launch only where the host
proved [`uniform_offsets_fit`](@ref). `BlockBase{AI}` is the fallback: a uniform pointer
per K block plus lane byte offsets in the address index type `AI`.
"""
abstract type CopyAddress end
struct UniformBase{AI} <: CopyAddress end
struct BlockBase{AI} <: CopyAddress end

copy_address(uniform::Bool, ::Type{AI}) where {AI} = uniform ? UniformBase{AI}() : BlockBase{AI}()

"""
    uniform_offsets_fit(rows, k, (xr, xk), element_bytes)

Host proof for [`UniformBase`](@ref) copies of one launched problem: every element of a
`rows` x `k` operand view (a tile's rows over the problem's whole K extent, element
`(r, k)` at `r*xr + k*xk`) lies within `typemax(UInt32)` bytes of the view's first one.
"""
uniform_offsets_fit(rows, k, (xr, xk), element_bytes) = xr >= 0 && xk >= 0 &&
    (Int128(max(rows - 1, 0)) * xr + Int128(max(k - 1, 0)) * xk) * element_bytes <= typemax(UInt32)

# Generation time: `origin` is the uniform element index of the tile at K = 0, `advance`
# the `(k, stride)` element term of the K block, `deltas` the copy's loop-invariant uniform
# `(count, stride)` element terms, `lane` holds the lane's byte offset from the origin.
# UniformBase keeps the deltas in the uniform base, so copies that share a lane offset
# share one 32-bit offset register, and adds the K advance to the lane offset modulo
# 2^32: the host proof makes that sum exact, so no intermediate needs a wider type. The
# K advance stays in the offset because only an offset that changes inside the loop
# keeps its 32-bit widening next to the load, where the backend can select the scalar
# base form; a loop-invariant lane offset is widened once before the loop.
index_type(::Union{UniformBase{AI},BlockBase{AI}}) where {AI} = AI
copy_origin(address, xo, r0, xr) = (AI = index_type(address); :($AI($xo) + $AI($r0) * $AI($xr)))
copy_base(::UniformBase, base, X, origin) = :($base = pointer($X, $origin))
copy_base(::BlockBase, base, X, origin) = nothing
uniform_terms(::Type{AI}, terms) where {AI} = [:($AI($n) * $AI($s)) for (n, s) in terms if n !== 0]
# A lane's offset from `(count, stride)` element terms, and that element offset in bytes.
lane_elements(::UniformBase, terms) = :(+($((:(($n % UInt32) * ($s % UInt32)) for (n, s) in terms)...)))
lane_elements(address::BlockBase, terms) = :(+($(uniform_terms(index_type(address), terms)...)))
lane_offset(::UniformBase, elements, bytes) = :(($elements % UInt32) * UInt32($bytes))
lane_offset(::BlockBase{AI}, elements, bytes) where {AI} = :($AI($elements) * $AI($bytes))
function copy_pointer(::UniformBase{AI}, base, X, origin, advance, deltas, lane, bytes) where {AI}
    delta = uniform_terms(AI, deltas)
    shifted = isempty(delta) ? base : :(shift_base($base, (+($(delta...)) * $AI($bytes)) % UInt64))
    k, stride = advance
    :($shifted + ($lane + ($k % UInt32) * ($stride % UInt32) * UInt32($bytes)))
end
# A repetition's uniform delta joins its base as integer address arithmetic. A pointer
# offset lets the backend's strength reduction rebuild every repetition's address from
# repetition 0's lane address, one 64-bit vector add per copy (6 of the 8 copies of the
# gfx1151 two-buffer K32 loop); an integer sum stays an independent uniform base. A
# pointer that is not a device address (a heap and an offset) keeps its own arithmetic.
@inline shift_base(p::Ptr{T}, bytes::UInt64) where {T} = Ptr{T}(UInt64(p) + bytes)
@inline shift_base(p::Core.LLVMPtr{T,AS}, bytes::UInt64) where {T,AS} =
    reinterpret(Core.LLVMPtr{T,AS}, reinterpret(UInt64, p) + bytes)
@inline shift_base(p, bytes::UInt64) = p + bytes
copy_pointer(::BlockBase{AI}, base, X, origin, advance, deltas, lane, bytes) where {AI} =
    :(pointer($X, +($origin, $(uniform_terms(AI, (advance, deltas...))...))) + $lane)

# ── staging: global -> registers -> shared ───────────────────────────────────

"Four elements of `X` from `x0` on, `xs` apart, as one shared vector of `T`."
@inline gather4(::Type{T}, X, x0, xs) where {T} =
    @inbounds (VecElement(T(X[x0])), VecElement(T(X[x0 + xs])),
               VecElement(T(X[x0 + 2xs])), VecElement(T(X[x0 + 3xs])))

"""Four elements of a guarded copy as one shared vector of `T`: tile coordinates `c`,
`c + step`, ... through [`predicated_load`](@ref), zero outside `residue`."""
@inline gather4(::Type{T}, X, origin, source, c, step, residue, runtime) where {T} =
    ntuple(d -> VecElement(predicated_load(T, X, origin, source,
                                           map((x, s) -> x + oftype(x, d - 1) * s, c, step), residue, runtime)), Val(4))

"Sixteen bytes at element `i` of `X` as four words: one wide load (SPIR-V vectors stop at 4)."
@inline vload16(X, i) = load16(pointer(X, i))
# The alignment is stated: derived from an fp16 element address it would only be 2,
# and the load would be split.
@inline load16(p::Ptr) = Core.Intrinsics.pointerref(reinterpret(Ptr{U4}, p), 1, 16)
@inline load16(p::Core.LLVMPtr) = unsafe_load(Mantle.retype_pointer(U4, p), 1, Val(16))
@inline load16(p) = unsafe_load(Mantle.retype_pointer(U4, p))

# GEMM operands remain unchanged during the dispatch. Read-only loads let the
# native driver keep prefetched input vectors in its read cache.
@inline readonly16(p::Union{Ptr,Core.LLVMPtr}) =
    Shaders.invariant_pointerref(Mantle.retype_pointer(U4, p), 0, Val(16))
@inline readonly16(p) = load16(p)

"The four-element vectors sixteen bytes of `T` hold."
@inline vectors(::Type{Float32}, v::U4) = (Base.llvmcall("""
    %f = bitcast <4 x i32> %0 to <4 x float>
    ret <4 x float> %f""", V4f, Tuple{U4}, v),)
@inline vectors(::Type{Float16}, v::U4) = (
    Base.llvmcall("""
        %s = shufflevector <4 x i32> %0, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
        %h = bitcast <2 x i32> %s to <4 x half>
        ret <4 x half> %h""", V4h, Tuple{U4}, v),
    Base.llvmcall("""
        %s = shufflevector <4 x i32> %0, <4 x i32> poison, <2 x i32> <i32 2, i32 3>
        %h = bitcast <2 x i32> %s to <4 x half>
        ret <4 x half> %h""", V4h, Tuple{U4}, v))

"A vector converted to the shared element type."
@inline tosmem(::Type{T}, v::NTuple{4,VecElement{T}}) where {T} = v
@inline tosmem(::Type{T}, v::NTuple{4,VecElement{S}}) where {T,S} =
    (VecElement(T(v[1].value)), VecElement(T(v[2].value)), VecElement(T(v[3].value)), VecElement(T(v[4].value)))

@inline function stagevectors(cfg, ::Type{T}, v::U4) where {T}
    smemtype(cfg) === U4 && return (v,)
    map(x -> tosmem(stagingtype(cfg), x), vectors(T, v))
end

@inline packhalves(a, b) = VecElement(UInt32(reinterpret(UInt16, a)) |
                                     (UInt32(reinterpret(UInt16, b)) << 16))
"One shared vector of four or eight elements: from `x0` on, `xs` apart."
@inline function gatherstage(cfg, X, x0, xs)
    T = stagingtype(cfg)
    a = gather4(T, X, x0, xs)
    sharedwidth(cfg) == 4 && return a
    packstage(a, gather4(T, X, x0 + 4xs, xs))
end
"The same of a guarded copy: from tile coordinate `c` on, `step` apart, zero outside `residue`."
@inline function gatherstage(cfg, X, origin, source, c, step, residue, runtime)
    T = stagingtype(cfg)
    a = gather4(T, X, origin, source, c, step, residue, runtime)
    sharedwidth(cfg) == 4 && return a
    packstage(a, gather4(T, X, origin, source, map((x, s) -> x + oftype(x, 4) * s, c, step), step, residue, runtime))
end
@inline packstage(a, b) = (packhalves(a[1].value,a[2].value), packhalves(a[3].value,a[4].value),
                           packhalves(b[1].value,b[2].value), packhalves(b[3].value,b[4].value))

"""
    staging(cfg, op, cont, mode, Tg, address) -> (; setup, fetches, stores)

The staging of operand `op`'s R x BK block as a copy program: `setup` (once, before the
K loop: each pass's shared index and global base), and per copy (one pass of the
workgroup over the block) its `fetches` (global into registers, for the block at `kf`)
and `stores` (registers into shared, at buffer offset `off`) expressions.

Element (r, k) of `X` is at `xo + r*xr + k*xk`. Consecutive lanes walk the operand's
contiguous dimension `cont`; a shared vector holds four or eight elements along the atom's
`vecdim`. `mode` is `:vec` (host-checked alignment, contiguous dimension = vecdim: a
lane loads 16 bytes at once and stores them as consecutive shared vectors), `:plain`
(element loads, no guards) or `:guarded` (element loads predicated by the operand's
residue, [`predicated_load`](@ref): zero past the edges, without a branch). The
16-byte loads address the operand as the [`CopyAddress`](@ref) `address` says.
"""
function staging(cfg, op::Symbol, cont::Symbol, mode::Symbol, Tg, address::CopyAddress)
    vec = mode === :vec
    p = params(cfg); AT = p.AT; I = p.I
    R = op === :A ? bm(cfg) : bn(cfg); BK = bk(cfg); WG = wgsize(cfg)
    vd = vecdim(cfg, Val(op)); LD = smem_ld(cfg, op); layout = shared_layout(cfg, Val(op))
    s, X = op === :A ? (:sA, :A) : (:sB, :B)
    xo, xr, xk, r0, RT = op === :A ? (:ao, :ar, :ac, :tm, :M) : (:bo, :bc, :br, :tn, :N)
    V = vec ? 16 ÷ sizeof(Tg) : sharedwidth(cfg)
    W = V ÷ sharedwidth(cfg)
    nr, nk = vd === :k ? (R, BK ÷ V) : (R ÷ V, BK)
    nv = nr * nk
    @assert nv % WG == 0 "staging $nv loads over $WG lanes"
    setup = quote end; fetches = Expr[]; stores = Expr[]
    base = Symbol(op, mode, :base); origin = copy_origin(address, xo, r0, xr)
    vec && push!(setup.args, copy_base(address, base, X, origin))
    for rep in 0:nv ÷ WG - 1
        si, gb, rr, kk, v, lo = (Symbol(op, mode, x, rep) for x in (:si, :gb, :rr, :kk, :v, :lo))
        fastr = cont === :r
        coords = fastr ? :((vr, vk) = splitidx(tid + $I($(rep * WG)), Val($nr))) :
                         :((vk, vr) = splitidx(tid + $I($(rep * WG)), Val($nk)))
        push!(setup.args, quote
            $coords
            $rr = $(vd === :k ? :vr : :(vr * $I($V)))
            $kk = $(vd === :k ? :(vk * $I($V)) : :vk)
            $si = $(vd === :k ? shared_index(layout, (:($I(1)),), (:(vr * $I($LD)), :(vk * $I($W)))) :
                                shared_index(layout, (:($I(1)),), (:(vk * $I($LD)), :(vr * $I($W)))))
            $gb = $xo + ($r0 + $rr) * $xr + $kk * $xk
            # the 16-byte path: this lane's byte offset from the uniform base
            $lo = $(lane_offset(address, lane_elements(address, ((rr, xr), (kk, xk))), sizeof(Tg)))
        end)
        g = :($gb + kf * $xk)
        vstep = vd === :k ? xk : xr
        load = if vec
            # A uniform base and a lane byte offset (the Tensile port's addressing): an
            # element index per lane made the compiler redo 64-bit address math each block.
            load = prefetch_staging(cfg) ? :readonly16 : :load16
            :(stagevectors($cfg, $Tg, $load($(copy_pointer(address, base, X, origin, (:kf, xk), (), lo, sizeof(Tg))))))
        elseif mode === :plain
            :(gatherstage($cfg, $X, $g, $vstep))
        else
            # The operand tile from (r0, kf) on, its residue the operand's rows and K left.
            step = vd === :k ? :(($I(0), $I(1))) : :(($I(1), $I(0)))
            :(gatherstage($cfg, $X, $xo + $r0 * $xr + kf * $xk, $(operand_source((R, BK))), ($rr, $kk), $step,
                          ($RT - $r0, K - kf), ($xr, $xk)))
        end
        push!(fetches, :($v = $load))
        push!(stores, vec ? Expr(:block, (:(@inbounds $s[$si + off + $I($(w - 1))] = $v[$w]) for w in 1:W)...) :
                            :(@inbounds $s[$si + off] = $v))
    end
    return (; setup, fetches = Tuple(fetches), stores = Tuple(stores))
end

"""
    legal(cfg, Tg) -> Bool

Whether `cfg`'s staging spreads evenly over its lanes for operands of element type `Tg`,
with element loads and with 16-byte ones: what `staging` asserts, asked up front.
"""
# The configuration and element type are compile-time values at launch. Keep
# these checks inline so each call does not re-evaluate the tile layout.
@inline function legal(cfg, Tg; wide=true)
    p = params(cfg)
    (p.ST == 1 || (p.EXACT && (p.ST == 2 || prefetch_staging(cfg)))) || return false
    packed_staging(cfg) && !(p.AT <: Cooperative) && return false
    # Register tiles have a fixed fragment layout; only matrix loads can select
    # either row- or column-major shared operands.
    if !(p.AT <: Cooperative)
        all(op -> vecdim(cfg, op) === vecdim(p.AT, op), (Val(:A), Val(:B))) || return false
    end
    if p.AT <: Cooperative
        # VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986 applies to shared
        # memory too. An eight-byte stride happened to work on RADV but read
        # incorrect fragments on NVIDIA; it is not a portable tuning option.
        for (op, rows) in ((:A, atom_m(p.AT)), (:B, atom_k(p.AT)))
            alignment = min(16, rows * sizeof(Float16))
            smem_ld(cfg, op) * sizeof(smemtype(cfg)) % alignment == 0 || return false
        end
    end
    for op in (:A, :B), V in (wide ? (sharedwidth(cfg), 16 ÷ sizeof(Tg)) : (sharedwidth(cfg),))
        staginglegal(cfg, op, V) || return false
    end
    return true
end

# A padded tile is legal as its staging is. A swizzled one needs register tiles (strided
# matrix loads cannot swizzle), a power-of-two tile holding every swizzled bit, and units
# of whole staged vector groups (a staging store writes V÷sw consecutive vectors).
layoutlegal(::Layout, cfg, op, V) = true
function layoutlegal(::ComposedLayout{Swizzle{B,M,S}}, cfg, op, V) where {B,M,S}
    n = smem_len(cfg, op)
    !(atomof(cfg) <: Cooperative) && S >= 0 && ispow2(n) && M + S + B <= trailing_zeros(n) &&
        trailing_zeros(max(1, V ÷ sharedwidth(cfg))) <= M
end

@inline function staginglegal(cfg, op, V)
    R = op === :A ? bm(cfg) : bn(cfg)
    BK = bk(cfg); vd = vecdim(cfg, Val(op))
    (vd === :k ? BK % V == 0 : R % V == 0) && (R * BK ÷ V) % wgsize(cfg) == 0 &&
        layoutlegal(shared_layout(cfg, Val(op)), cfg, op, V)
end
