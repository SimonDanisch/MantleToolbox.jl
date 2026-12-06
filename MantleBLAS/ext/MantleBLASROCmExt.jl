# Mantle's ROCm device: AMDGPU's compiler takes `maxthreads`, and its kernels address
# global memory with 64-bit integers. Mantle is a trigger too, so this extension's
# triggers strictly contain those of Mantle's ROCm extension: Julia loads that one
# first, also when it precompiles this one.
module MantleBLASROCmExt

import AMDGPU, Mantle, MantleBLAS

const ROCmDevice = Base.get_extension(Mantle, :MantleROCmExt).ROCmDevice

MantleBLAS.supports_workgroup_bound(::Type{ROCmDevice}) = true
MantleBLAS.address_index_type(::Type{ROCmDevice}) = Int64

end
