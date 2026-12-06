# ── launches ─────────────────────────────────────────────────────────────────
#
# MantleBLAS launches its kernels as plain KernelInterface kernels on the operands'
# Mantle device: `KI.kernel_function`, then a call with `ndrange` and `workgroupsize`.
# A split-K product is two such launches, the GEMM and its reduction.

"""
    KernelLaunch(kern, args, ndrange, group; workgroup_bound = nothing)

One kernel launch, chosen but not yet submitted: `kern(args...)` over `ndrange`
work-items in workgroups of `group`. `workgroup_bound` is an optional compiler
maximum for this kernel only; it must be at least `group` and needs a backend that
[`supports_workgroup_bound`](@ref). `nothing` keeps the backend compiler defaults.
"""
struct KernelLaunch{K,A}
    kern::K
    args::A
    ndrange::Int
    group::Int
    workgroup_bound::Union{Nothing,Int}
end
KernelLaunch(kern, args, ndrange::Integer, group::Integer; workgroup_bound::Union{Nothing,Integer} = nothing) =
    KernelLaunch(kern, args, Int(ndrange), Int(group), workgroup_bound === nothing ? nothing : Int(workgroup_bound))

"""Whether the device's kernel compiler takes a maximum workgroup size (`maxthreads`).
The ROCm and CUDA extensions answer `true` for Mantle's devices of those backends."""
supports_workgroup_bound(::Type{<:Mantle.Device}) = false
supports_workgroup_bound(dev::Mantle.Device) = supports_workgroup_bound(typeof(dev))

"""Integer type for full-array address arithmetic in the device's kernels, independent
of workgroup indices and tile-local lane offsets. Backends with pointer-width integer
arithmetic answer Int64; on the others, the host proves the full element and byte range
fits Int32 before launch."""
address_index_type(::Type{<:Mantle.Device}) = Int32
address_index_type(dev::Mantle.Device) = address_index_type(typeof(dev))
# Mantle compiles its Vulkan backend in wherever a Vulkan loader exists. Its device
# creation requires `shaderInt64`, physical storage-buffer address arithmetic included.
@static if isdefined(Mantle, :LavaDevice)
    address_index_type(::Type{Mantle.LavaDevice}) = Int64
end

"The backend compiler options for a launch's workgroup bound."
compile_options(dev, ::Nothing, group) = (;)
function compile_options(dev, bound::Int, group)
    supports_workgroup_bound(dev) || throw(ArgumentError(
        "$(typeof(dev)) does not implement compiler workgroup bounds"))
    limit = Mantle.caps(dev).workgrouplimit
    group <= bound <= limit || throw(ArgumentError(
        "workgroup_bound must be between the workgroup size $group and device limit $limit, got $bound"))
    return (; maxthreads = bound)
end

"""
    launch!(dev, launches)

Compile each [`KernelLaunch`](@ref) as a KernelInterface kernel for `dev` and submit
them in order, each an ordinary launch on the device's queue.
"""
function launch!(dev, launches::Union{Tuple,AbstractVector})
    foreach(l -> launch!(dev, l), launches)
    return nothing
end
function launch!(dev, l::KernelLaunch)
    tt = Tuple{map(a -> Core.Typeof(KI.argconvert(dev, a)), l.args)...}
    k = KI.kernel_function(dev, l.kern, tt; compile_options(dev, l.workgroup_bound, l.group)...)
    k(l.args...; ndrange = l.ndrange, workgroupsize = l.group)
    return nothing
end
