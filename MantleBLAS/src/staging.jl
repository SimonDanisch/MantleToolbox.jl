# ── staging: global -> registers -> shared ───────────────────────────────────

"Four elements of `X` from `x0` on, `xs` apart, as one shared vector of `T`."
@inline gather4(::Type{T}, X, x0, xs) where {T} =
    @inbounds (VecElement(T(X[x0])), VecElement(T(X[x0 + xs])),
               VecElement(T(X[x0 + 2xs])), VecElement(T(X[x0 + 3xs])))

"The same, component `d` zero unless `ok & (d < left)`, loading nothing there."
@inline gather4(::Type{T}, X, x0, xs, ok::Bool, left) where {T} =
    @inbounds (VecElement(ok & (0 < left) ? T(X[x0]) : zero(T)),
               VecElement(ok & (1 < left) ? T(X[x0 + xs]) : zero(T)),
               VecElement(ok & (2 < left) ? T(X[x0 + 2xs]) : zero(T)),
               VecElement(ok & (3 < left) ? T(X[x0 + 3xs]) : zero(T)))

"Sixteen bytes at element `i` of `X` as four words: one wide load (SPIR-V vectors stop at 4)."
@inline vload16(X, i) = load16(pointer(X, i))
# The alignment is stated: derived from an fp16 element address it would only be 2,
# and the load would be split.
@inline load16(p::Ptr) = Core.Intrinsics.pointerref(reinterpret(Ptr{U4}, p), 1, 16)
@inline load16(p) = unsafe_load(Lava.reinterpret_pointer(U4, p))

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

"""
    staging(cfg, op, cont, mode, Tg) -> (setup, fetch, store)

The staging of operand `op`'s R x BK block, as three expressions: `setup` (once, before
the K loop: each pass's shared index and global base), `fetch` (global into registers,
for the block at `kf`) and `store` (registers into shared, at buffer offset `off`).

Element (r, k) of `X` is at `xo + r*xr + k*xk`. Consecutive lanes walk the operand's
contiguous dimension `cont`; a shared vector holds four elements along the atom's
`vecdim`. `mode` is `:vec` (host-checked alignment, contiguous dimension = vecdim: a
lane loads 16 bytes at once and stores them as consecutive shared vectors), `:plain`
(element loads, no guards) or `:guarded` (element loads, zero past the edges).
"""
function staging(cfg, op::Symbol, cont::Symbol, mode::Symbol, Tg)
    vec = mode === :vec
    p = params(cfg); AT = p.AT; I = p.I
    T = scalartype(smemtype(AT))
    R = op === :A ? bm(cfg) : bn(cfg); BK = bk(cfg); WG = wgsize(cfg)
    vd = vecdim(AT, Val(op)); LD = smem_ld(cfg, op)
    s, X = op === :A ? (:sA, :A) : (:sB, :B)
    xo, xr, xk, r0, RT = op === :A ? (:ao, :ar, :ac, :tm, :M) : (:bo, :bc, :br, :tn, :N)
    V = vec ? 16 ÷ sizeof(Tg) : 4          # elements per load (pass)
    W = V ÷ 4                              # shared vectors per load
    nr, nk = vd === :k ? (R, BK ÷ V) : (R ÷ V, BK)
    nv = nr * nk
    @assert nv % WG == 0 "staging $nv loads over $WG lanes"
    setup = quote end; fetch = quote end; store = quote end
    for rep in 0:nv ÷ WG - 1
        si, gb, rr, kk, v, lo = (Symbol(op, mode, x, rep) for x in (:si, :gb, :rr, :kk, :v, :lo))
        fastr = cont === :r
        coords = fastr ? :((vr, vk) = splitidx(tid + $I($(rep * WG)), Val($nr))) :
                         :((vk, vr) = splitidx(tid + $I($(rep * WG)), Val($nk)))
        push!(setup.args, quote
            $coords
            $rr = $(vd === :k ? :vr : :(vr * $I($V)))
            $kk = $(vd === :k ? :(vk * $I($V)) : :vk)
            $si = $(vd === :k ? :($I(1) + vr * $I($LD) + vk * $I($W)) : :($I(1) + vk * $I($LD) + vr * $I($W)))
            $gb = $xo + ($r0 + $rr) * $xr + $kk * $xk
            # the 16-byte path: this lane's byte offset from the block's uniform base
            $lo = (($rr * $xr + $kk * $xk) * $(sizeof(Tg))) % UInt32
        end)
        g = :($gb + kf * $xk)
        vstep = vd === :k ? xk : xr
        load = if vec
            # A uniform base and a 32-bit lane offset (the Tensile port's addressing): an
            # element index per lane made the compiler redo 64-bit address math each block.
            :(vectors($Tg, load16(pointer($X, $xo + $r0 * $xr + kf * $xk) + $lo)))
        elseif mode === :plain
            :(gather4($T, $X, $g, $vstep))
        elseif vd === :k
            :(gather4($T, $X, $g, $vstep, $r0 + $rr < $RT, K - (kf + $kk)))
        else
            :(gather4($T, $X, $g, $vstep, kf + $kk < K, $RT - ($r0 + $rr)))
        end
        push!(fetch.args, :($v = $load))
        if vec
            for w in 1:W
                push!(store.args, :(@inbounds $s[$si + off + $I($(w - 1))] = tosmem($T, $v[$w])))
            end
        else
            push!(store.args, :(@inbounds $s[$si + off] = $v))
        end
    end
    return setup, fetch, store
end

"""
    legal(cfg, Tg) -> Bool

Whether `cfg`'s staging spreads evenly over its lanes for operands of element type `Tg`,
with element loads and with 16-byte ones: what `staging` asserts, asked up front.
"""
function legal(cfg, Tg; wide=true)
    p = params(cfg)
    (p.ST == 1 || (p.ST == 2 && p.EXACT)) || return false
    if p.AT <: Cooperative
        # VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986 applies to shared
        # memory too. An eight-byte stride happened to work on RADV but read
        # incorrect fragments on NVIDIA; it is not a portable tuning option.
        for (op, rows) in ((:A, atom_m(p.AT)), (:B, atom_k(p.AT)))
            alignment = min(16, rows * sizeof(Float16))
            smem_ld(cfg, op) * sizeof(smemtype(p.AT)) % alignment == 0 || return false
        end
    end
    for op in (:A, :B), V in (wide ? (4, 16 ÷ sizeof(Tg)) : (4,))
        staginglegal(cfg, op, V) || return false
    end
    return true
end

function staginglegal(cfg, op, V)
    R = op === :A ? bm(cfg) : bn(cfg)
    BK = bk(cfg); vd = vecdim(atomof(cfg), Val(op))
    (vd === :k ? BK % V == 0 : R % V == 0) && (R * BK ÷ V) % wgsize(cfg) == 0
end
