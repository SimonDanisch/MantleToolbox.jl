# Mantle's ROCm device: its kernels address global memory with 64-bit integers. Mantle
# is a trigger too, so this extension's triggers strictly contain those of Mantle's ROCm
# extension: Julia loads that one first, also when it precompiles this one.
module MantleBLASROCmExt

import AMDGPU, Mantle, MantleBLAS

const ROCmDevice = Base.get_extension(Mantle, :MantleROCmExt).ROCmDevice

MantleBLAS.address_index_type(::Type{ROCmDevice}) = Int64

end
