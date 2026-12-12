# Sampling candidates on the device: the K largest logits in Julia's `argmax`
# order. Equal values rank by ascending index, and NaN ranks above every number.
# Each run of TOPK_PARTS has its own workgroup.
const TOPK_PARTS = 256
# Local memory for one result per subgroup of a 256-wide workgroup, subgroups of
# at least 4 lanes.
const TOPK_SUBGROUPS = 64

"""(vb, ib) ranks above (va, ia) in Julia's `argmax` order."""
@inline outranks(vb, ib, va, ia) = isless(va, vb) || (isequal(va, vb) && ib < ia)

# The best of the 256 work-items' candidates, returned to all of them. Each
# subgroup reduces with shuffles onto its first lane; lane `l` only reads lanes
# above it, so the leaders are exact for any power-of-two subgroup size. The
# subgroup results, 256 ÷ the subgroup size of them, meet in local memory:
# lavapipe's subgroups are 8 lanes, so a fixed 32-lane segment read past them.
# The caller places a barrier before the next call writes `vals` again.
@inline function workgroup_best(vals, idxs, bv::Float32, bi::Int32)
    sg = Int32(KI.get_sub_group_size())
    offset = sg >> Int32(1)
    while offset > Int32(0)
        ov = KI.shfl_down(bv, offset)
        oi = KI.shfl_down(bi, offset)
        if outranks(ov, oi, bv, bi)
            bv = ov
            bi = oi
        end
        offset >>= Int32(1)
    end
    if KI.get_sub_group_local_id() == 1
        slot = Int32(KI.get_sub_group_id())
        @inbounds vals[slot] = bv
        @inbounds idxs[slot] = bi
    end
    KI.barrier()
    bv = @inbounds vals[1]
    bi = @inbounds idxs[1]
    for s in Int32(2):(Int32(256) ÷ sg)
        sv = @inbounds vals[s]
        si = @inbounds idxs[s]
        if outranks(sv, si, bv, bi)
            bv = sv
            bi = si
        end
    end
    return bv, bi
end

# Each workgroup picks its run's K best in K rounds. Every round takes the best
# entry ranked below the previous pick. (NaN32, -1) ranks above every entry and
# starts the first round.
function topk_partial_kernel!(pv, pidx, x, n::Int32, ::Val{K}) where {K}
    vals = KI.localmemory(Float32, Val((TOPK_SUBGROUPS,)))
    idxs = KI.localmemory(Int32, Val((TOPK_SUBGROUPS,)))
    t = Int32(KI.get_local_id().x - 1)
    wg = Int32(KI.get_group_id().x - 1)
    per = (n + Int32(TOPK_PARTS - 1)) >> Int32(trailing_zeros(TOPK_PARTS))
    lo = wg * per
    hi = min(lo + per, n)
    last_v = NaN32
    last_i = Int32(-1)
    for r in Int32(0):Int32(K - 1)
        bv = -Inf32
        bi = typemax(Int32)
        i = lo + t
        while i < hi
            v = @inbounds Float32(x[i + Int32(1)])
            if outranks(last_v, last_i, v, i) && outranks(v, i, bv, bi)
                bv = v
                bi = i
            end
            i += Int32(256)
        end
        last_v, last_i = workgroup_best(vals, idxs, bv, bi)
        # Every work-item reads the pick before the next round reuses `vals`.
        KI.barrier()
        if t == Int32(0)
            @inbounds pv[wg * Int32(K) + r + Int32(1)] = last_v
            @inbounds pidx[wg * Int32(K) + r + Int32(1)] = last_i
        end
    end
    return nothing
end

# Work-item t merges run t's sorted picks. Each round takes the best head, and
# only the run holding it advances, because indices are unique across runs.
function topk_final_kernel!(out, pv, pidx, ::Val{K}) where {K}
    vals = KI.localmemory(Float32, Val((TOPK_SUBGROUPS,)))
    idxs = KI.localmemory(Int32, Val((TOPK_SUBGROUPS,)))
    t = Int32(KI.get_local_id().x - 1)
    head = Int32(0)
    for r in Int32(0):Int32(K - 1)
        hv = -Inf32
        hi = typemax(Int32)
        if head < Int32(K)
            hv = @inbounds pv[t * Int32(K) + head + Int32(1)]
            hi = @inbounds pidx[t * Int32(K) + head + Int32(1)]
        end
        v, j = workgroup_best(vals, idxs, hv, hi)
        KI.barrier()
        if head < Int32(K) && hi == j && isequal(hv, v)
            head += Int32(1)
        end
        if t == Int32(0)
            @inbounds out[r + Int32(1)] = j
            @inbounds out[Int32(K) + r + Int32(1)] = reinterpret(Int32, v)
        end
    end
    return nothing
end

"""
    declare_topk!(g, out, x, Val(K); name)

Declare into `g` the `K` largest entries of `x` in Julia's `argmax` order.
Equal values rank by ascending index, and NaN ranks above every number.
`out[1:K]` receives their zero-based indices, best first, and `out[K+1:2K]`
the bits of their Float32 values, so one Int32 readback carries both.
"""
function declare_topk!(g, out, x, ::Val{K}; name::AbstractString) where {K}
    1 <= K <= 256 || throw(ArgumentError("declare_topk! supports 1 to 256 entries"))
    length(out) == 2K || throw(DimensionMismatch("declare_topk! needs 2K output entries"))
    length(x) >= K || throw(DimensionMismatch("declare_topk! needs at least K inputs"))
    pv = Mantle.Transient.Buffer(g, Float32, (K * TOPK_PARTS,))
    pidx = Mantle.Transient.Buffer(g, Int32, (K * TOPK_PARTS,))
    Mantle.dispatch!(g, topk_partial_kernel!, (pv, pidx, x, Int32(length(x)), Val(K)),
                     TOPK_PARTS * 256; group = 256, name = string(name, ".parts"))
    Mantle.dispatch!(g, topk_final_kernel!, (out, pv, pidx, Val(K)), 256; group = 256, name)
    return nothing
end
