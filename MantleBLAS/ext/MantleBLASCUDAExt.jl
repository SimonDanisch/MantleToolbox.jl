# Mantle's CUDA device: CUDA.jl's compiler takes `maxthreads`, and its kernels address
# global memory with 64-bit integers. Mantle is a trigger too, so this extension's
# triggers strictly contain those of Mantle's CUDA extension: Julia loads that one
# first, also when it precompiles this one.
module MantleBLASCUDAExt

import CUDACore, Mantle, MantleBLAS

const CUDADevice = Base.get_extension(Mantle, :MantleCUDAExt).CUDADevice

MantleBLAS.supports_workgroup_bound(::Type{CUDADevice}) = true
MantleBLAS.address_index_type(::Type{CUDADevice}) = Int64

end
