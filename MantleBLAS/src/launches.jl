# ── launches ─────────────────────────────────────────────────────────────────
#
# MantleBLAS launches its kernels as plain KernelInterface kernels on the operands'
# Mantle device: `KI.kernel_function`, then a call with `ndrange` and `workgroupsize`.
# A split-K product is two such launches, the GEMM and its reduction.

"""
    KernelLaunch(kern, args, ndrange, group)

One kernel launch, chosen but not yet submitted: `kern(args...)` over `ndrange`
work-items in workgroups of `group`.
"""
struct KernelLaunch{K,A}
    kern::K
    args::A
    ndrange::Int
    group::Int
end
KernelLaunch(kern, args, ndrange::Integer, group::Integer) =
    KernelLaunch(kern, args, Int(ndrange), Int(group))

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
    # Every kernel is compiled for the workgroup it launches with, as Tensile's kernels
    # (`.max_flat_workgroup_size`, Signature.py) and CUTLASS's (`__launch_bounds__`,
    # device_kernel.h) are: ROCm's compiler otherwise assumes 1024 work-items and caps
    # registers to fit them (the K32 reference plan ran at 4 TFLOPS on gfx1151 without).
    # A Vulkan or WebGPU shader declares its workgroup size anyway and ignores the option.
    k = KI.kernel_function(dev, l.kern, tt; maxthreads = l.group)
    k(l.args...; ndrange = l.ndrange, workgroupsize = l.group)
    return nothing
end
