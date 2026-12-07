# One GEMM kernel for every math unit: a workgroup tile of WM x WN subgroups, each owning
# STM x STN atoms, K in blocks of KA atoms. An atom is the unit a subgroup multiplies
# with: scalar FMA (a configured lane grid and register block) or a cooperative matrix (32 lanes,
# dimensions from the device capability table). The body is written once; an atom
# contributes its shared-memory layout and five expressions (zero, load_a, load_b,
# mma, store). Which configuration runs is chosen
# per device and shape (select.jl).
module MantleBLAS

import KernelInterface as KI
# The device vocabulary: matrices, mapped loads and stores, phase boundaries.
import Shaders
using Mantle
using Mantle: splitidx, gemmstrides, AcceleratedMatrix,
              MatrixA, MatrixB, Accumulator, coopmat_length, coopmat_getcomp, coopmat_setcomp

const V4f = NTuple{4,VecElement{Float32}}
const V4h = NTuple{4,VecElement{Float16}}
const U4 = NTuple{4,VecElement{UInt32}}

include("atoms.jl")
include("config.jl")
include("staging.jl")
include("layouts.jl")
include("partitions.jl")
include("plans.jl")
include("traversal.jl")
include("pipeline_schedule.jl")
include("fragments.jl")
include("kernel.jl")
include("launches.jl")
include("host.jl")
include("mapped_matrix.jl")
include("plan_lowering.jl")
include("plan_host.jl")
include("gemv.jl")
include("select.jl")
include("tuning_cache.jl")
include("plan_selection.jl")
include("tuning.jl")

export gemm!, tune, clear_tuning!, ExecutionChoice

end # module
