# One GEMM kernel generator for every math unit. Every kernel is a plan derived from the
# operation and the device's facts (derive.jl): a workgroup tile of WM x WN subgroups, each
# owning STM x STN atoms, K in tiles of KA atoms; copies into shared tiles whose layouts
# follow the atoms' operand contracts; a software pipeline in IREE's stages. An atom is the
# unit a subgroup multiplies with: scalar outer products or a matrix instruction from the
# device's shape table.
module MantleBLAS

import KernelInterface as KI
import TOML
# The device vocabulary: matrices, mapped loads and stores, phase boundaries.
import Shaders
using Mantle
using Mantle: splitidx, gemmstrides, AcceleratedMatrix,
              MatrixA, MatrixB, Accumulator, coopmat_length, coopmat_getcomp, coopmat_setcomp

const V4f = NTuple{4,VecElement{Float32}}
const V4h = NTuple{4,VecElement{Float16}}
const U4 = NTuple{4,VecElement{UInt32}}

include("atoms.jl")
include("layouts.jl")
include("partitions.jl")
include("tile.jl")
include("staging.jl")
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
# Generated functions here derive plans with everything above.
include("derive.jl")
include("gemv.jl")
include("select.jl")
include("convolution.jl")
include("packed_blocks.jl")
include("packed_int8.jl")
include("packed_gemv.jl")
include("gemm_codegen.jl")
include("tuning_cache.jl")
include("tuning.jl")
include("attention_derive.jl")
include("attention.jl")

export gemm!, conv!, tune, clear_tuning!, ExecutionChoice
export PackedInt8Weights
export attention!

# The package's table of tuned choices ([`load_tuning!`](@ref)).
__init__() = (load_tuning!(); nothing)

end # module
