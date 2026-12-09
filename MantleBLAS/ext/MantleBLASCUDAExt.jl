# Mantle's CUDA device: its kernels address global memory with 64-bit integers. Mantle
# is a trigger too, so this extension's triggers strictly contain those of Mantle's CUDA
# extension: Julia loads that one first, also when it precompiles this one.
module MantleBLASCUDAExt

import CUDACore, Mantle, MantleBLAS

const CUDADevice = Base.get_extension(Mantle, :MantleCUDAExt).CUDADevice

MantleBLAS.address_index_type(::Type{CUDADevice}) = Int64

end
