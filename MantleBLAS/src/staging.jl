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

"""
    bounded_offset_type(rows, k, (xr, xk), element_bytes) -> UInt32 or UInt64

The unsigned type of the byte offsets and limits of a guarded block's `Shaders.bounded_load`s
or `bounded_store!`s, decided on the host per launch: `rows` x `k` elements of the block lie
inside the operand (element `(r, k)` at `r*xr + k*xk`). `UInt32` where every one of them ends
below `typemax(UInt32)`, the most a 32-bit limit says, so the limit cut there
([`residue_limit`](@ref)) still covers it: Tensile's 32-bit lane offsets under a buffer limit
cut from a 64-bit shadow. Otherwise `UInt64`: offsets and limits in 64 bits, CUTLASS's 64-bit
operand strides (cutlass/detail/layout.hpp, `TagToStrideA`/`TagToStrideB`), for the tiles of
operands whose blocks span more than 4 GiB. Accesses outside the operand have their offsets
replaced, or reach only dropped rows of C, and need no proof.
"""
function bounded_offset_type(rows, k, (xr, xk), element_bytes)
    xr >= 0 && xk >= 0 || throw(ArgumentError("guarded tiles address operands with nonnegative strides"))
    (Int128(max(rows - 1, 0)) * xr + Int128(max(k - 1, 0)) * xk + 1) * element_bytes <= typemax(UInt32) ?
        UInt32 : UInt64
end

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
# An unsigned offset of type `U` from `(count, stride)` element terms, and that element
# offset in bytes, modulo 2^(8 sizeof(U)): a host proof makes it exact.
offset_elements(::Type{U}, terms) where {U<:Unsigned} = :(+($((:(($n % $U) * ($s % $U)) for (n, s) in terms)...)))
byte_offset(::Type{U}, elements, bytes) where {U<:Unsigned} = :(($elements % $U) * $U($bytes))
# A lane's offset from `(count, stride)` element terms, and that element offset in bytes.
lane_elements(::UniformBase, terms) = offset_elements(UInt32, terms)
lane_elements(address::BlockBase, terms) = :(+($(uniform_terms(index_type(address), terms)...)))
lane_offset(::UniformBase, elements, bytes) = byte_offset(UInt32, elements, bytes)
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

# ── copies: global -> registers -> shared ────────────────────────────────────

"""
    residue_limit(rows, ks, xr, xk, bytes, U)

The byte limit, of the [`bounded_offset_type`](@ref) `U`, of a guarded block's bounded
accesses: from the block's origin to the operand's last element, `rows` rows and `ks` K
values on (each at least one), strides `xr`, `xk`, computed in the type of the address
arithmetic. A 32-bit limit is Tensile's buffer limit (KernelWriterAssembly.py 5250-5270,
8083-8117): the span is a 64-bit shadow, cut to `typemax(UInt32)` (`BufferLimit`) until it
fits. Each block's origin advances with its K offset and its limit is the span left from
there, so origin plus limit stays the operand's end (8603-8608) wherever no cut applies. An
`Int32` span is one the host proved to fit. A 64-bit limit is the span itself.
"""
@inline residue_limit(rows::AI, ks::AI, xr::AI, xk::AI, bytes, ::Type{U}) where {AI,U<:Unsigned} =
    unsigned_limit(((rows - one(AI)) * xr + (ks - one(AI)) * xk + one(AI)) * AI(bytes), U)
@inline unsigned_limit(span::Int64, ::Type{UInt32}) = min(span, Int64(typemax(UInt32))) % UInt32
@inline unsigned_limit(span::Int32, ::Type{UInt32}) = span % UInt32
@inline unsigned_limit(span::Union{Int32,Int64}, ::Type{UInt64}) = span % UInt64

# Sixteen bytes as four words: one wide load (SPIR-V vectors stop at 4).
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

"""
    legal(cfg, Tg) -> Bool

Whether `cfg`'s copies spread evenly over its lanes for operands of element type `Tg`,
with element loads and with 16-byte ones ([`config_copy_ownership`](@ref)), asked up front.
Derived once per signature.
"""
legal(cfg, ::Type{Tg}; wide=true) where {Tg} = legal(cfg, Tg, Val(wide))
# The derivation, which the generated `legal(::Type, ::Type, ::Val)` runs once per signature.
function legal(cfg, Tg, wide::Bool)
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

# A launch or selection with a constant configuration reads the answer as a constant.
# Defined after every function the derivation calls.
@generated legal(::Type{C}, ::Type{Tg}, ::Val{wide}) where {C<:Config,Tg,wide} = legal(C, Tg, wide)
