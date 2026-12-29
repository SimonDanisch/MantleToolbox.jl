"""
The kernel plans: one type per implementation an entry point can choose.

`kernel-library-review.md` findings 1 and 2. A plan is the whole decision — "this
call takes the fused cooperative-matrix kernel, at 64x32 with eight subgroups" —
carried as a value instead of recomputed. The entry points dispatch on the type
(`sdpa!(ctx, ::CoopMatSDPAPlan, …)`, `matmul!(ctx, ::MMCoopMatPlan, …)`), so a new
path is a new type and a new method rather than another branch.

They live together in one file, above every kernel, for a plain reason: a method
signature naming a type needs that type to exist when the method is DEFINED, and
the entry points are spread across `attention.jl`, `matmul.jl` and `conv.jl`,
each of which is included before at least one of the files that would otherwise
own its plan. The *constructors* stay with their kernels, where the measurements
that justify each field are.

Each is built on a live `M.DeviceCaps` and holds nothing cached at module scope
(`GUARDRAILS.md` §8), so a plan is per call and per device by construction.
"""

"""
    Decline(reason)

A refused plan, and *why*.

`nothing` says only that something did not apply, and a caller that wants to
react — or a test that wants to assert *which* rule fired — cannot. Two of those
reactions are live already: `:wrapped` is recoverable by densifying the operands
(see [`sdpa`](@ref)), and a refusal that exists because of a **known bug** must
say so rather than looking like a design decision, which is what
`blockfor`'s refusal of non-square attention needs when it lands here.
"""
struct Decline
    reason::Symbol
end

"""Whether this device supports the 16×16×16 half-input matrix operations
used by the fixed-shape packed and attention kernels."""
function coopmatkernels(dev::M.DeviceCaps)
    return dev.coopmat && dev.tile == M.GEMM_TILE
end

"""
    CoopMatSDPAPlan

The two-GEMM cooperative-matrix attention path: whether it applies, and with
what chunk. One decision, carried, instead of a `Bool` predicate
and a separate constant read six frames later.

## `chunk` — query rows per step

The score matrix is the whole memory cost of attention: `Lq x Lk` per (head,
batch), and this path needs it twice — fp32 out of the GEMM, fp16 into the next
one. At SAM 2's global blocks (Lq = Lk = 4096, 8 head-batches) that is 536 MB +
268 MB in one go, and it is why a single encode peaked over 11 GB where PyTorch
peaks at 1.6 (its SDPA dispatches to a fused kernel and never writes the matrix).

Chunking the QUERY axis costs nothing in arithmetic — same tiles, same tensor
cores, same total FLOPs — and divides the live score memory by `Lq / QCHUNK`.
Only the queries are chunked: the softmax reduces over KEYS, so a key-chunked
version would need the running-max rescaling that makes flash attention flash,
and flash measured 43.9 ms against this path's 4.08 on the same shape.

Rows are copied into a chunk-sized staging buffer rather than passed as a view,
because `coopmat_gemm!` conflates `M` with the leading dimension and a row slice
of a column-major matrix is not contiguous.

**2048 measured**, on SAM 2's global blocks (Lq = Lk = 4096, 8 head-batches):

    QCHUNK  chunks   p50 ms   min ms   S fp32 + P fp16
      512      8      400.1    398.5      101 MB
     1024      4      370.1    366.1      201 MB
     2048      2      352.4    350.0      403 MB
     4096      1      554.4    337.2      805 MB   <- OOMs mid-run and reclaims

Unchunked has the best floor and no ceiling: it needs 805 MB in one step, which
on a 20 GB card shared with a desktop pushes the pool into an OOM-retry that
dumps ~10 GB and costs more than chunking ever does. 2048 gives up ~13 ms
against that floor for 402 MB and, unlike it, is stable.

## `minl` — the sequence length below which this path is not worth taking

256. Below it the score matrix is small enough that the two extra passes over it
cost more than the tensor cores save, and the plain three-pass path wins.
"""
struct CoopMatSDPAPlan
    chunk::Int       # query rows per step, rounded onto the tile
    EP::Int          # head dimension padded onto the tile
    nbatch::Int
end

"""
    MMCoopMatPlan

The cooperative-matrix GEMM: whether it applies, and the padded `N` it runs at.
Like the attention plans, this carries the chosen geometry.
""" 
struct MMCoopMatPlan
    NP::Int          # N padded onto the tile
    tile::Int
end

"""
    MMGemvPlan

The batch-1 matrix-vector path: `Mantle.gemv!` instead of a cooperative-matrix GEMM
with fifteen sixteenths of every tile empty.

Carries nothing but the marker. Unlike `MMCoopMatPlan` there is no padded extent
to record — a GEMV has no tile to land on — and the block/unroll choice is
`Mantle.gemv_ncontig_config`'s, made per device from the operands it is given.
"""
struct MMGemvPlan end

"""
    MMInt8Plan

The weight is a [`QInt8Matrix`](@ref). Carries nothing: `N == 1` goes to the
int8 GEMV; short batches with a deep reduction reuse packed weights across
columns. Wider products use packed cooperative GEMM or dequantise for fp16 GEMM.
"""
struct MMInt8Plan end

"""
    MMKQuantPlan

The weight is a [`KQuantMatrix`](@ref), Q4_K or Q6_K. Narrow products quantize
the activations to int8 and take the packed-dot GEMV, a pass over the weight per
eight columns; wider ones the K-quant tensor-core GEMM, or, without one, the fp16
GEMM on a dequantized copy. `Q4K_GEMV_COLUMNS` has the measurements.
"""
struct MMKQuantPlan end

"""A ConvRot weight: rotate activations, then use the ordinary packed INT8 path."""
struct MMConvRotInt8Plan end

"""
    StridedOperand{T,N,P}

A declared view as `(root, offset, strides)` rather than as storage of its own.

A kernel that takes each operand as a base plus per-axis strides reads a permuted
or sliced view in place. MantleBLAS reads operands through their layouts,
so a permute only materializes when the chosen kernel requires it.

`Mantle.ResourceView` cannot express this: it is `(parent, dims, offset)`, so it
names a contiguous window and nothing else. This is the strided form, and it is
DNNKernels' rather than Mantle's because only the kernels here consume it; a
resource still reaches every other dispatch dense.

`stridedroot` answers `(root, offset)` and `Base.strides` the strides, which is
exactly what `flashstrides` already asks of an array operand.
"""
struct StridedOperand{T,N,P}
    parent::P
    dims::NTuple{N,Int}
    strides::NTuple{N,Int}
    offset::Int                 # in ELEMENTS, from the root's first
end

StridedOperand(parent, dims::NTuple{N,Int}, strides::NTuple{N,Int},
               offset::Integer) where {N} =
    StridedOperand{eltype(parent),N,typeof(parent)}(parent, dims, strides, Int(offset))

Base.size(s::StridedOperand) = s.dims
Base.size(s::StridedOperand, d::Integer) = d <= length(s.dims) ? s.dims[d] : 1
Base.eltype(::StridedOperand{T}) where {T} = T
Base.ndims(::StridedOperand{T,N}) where {T,N} = N
Base.length(s::StridedOperand) = prod(s.dims)
Base.strides(s::StridedOperand) = s.strides
