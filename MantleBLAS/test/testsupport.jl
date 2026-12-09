# What several test files share: a device of recorded facts, matrices that only have
# strides, and plans of chosen tiles by the derivation's rules.
module TestSupport
using Mantle, MantleBLAS, Shaders
import MantleBLAS as MB
using Mantle: DeviceCaps, MatrixShape
export RecordedDevice, RecordedMatrix, rowmajor, testtile, testplan, knownplan, fits, recordedcaps

"""`Mantle.caps` of HP's gfx1151 through RADV and through ROCm and of legion-boi's RTX 3070
Laptop through Vulkan (2026-12-09), the facts their backends state included."""
function recordedcaps()
    s(ab, acc, m, n, k) = MatrixShape(ab, acc, m, n, k, Shaders.SubgroupScope())
    r(ab, acc, m, n, k) = Shaders.MatrixShapeRange(s(ab, acc, m, n, k), 1024)
    hp = DeviceCaps(true, 16, 64, 32, 65536, 1024, 40, 32, NTuple{4,Int}[],
        [s(UInt8,UInt32,16,16,16), s(UInt8,Int32,16,16,16), s(Int8,Int32,16,16,16),
         s(Float16,Float16,16,16,16), s(Float16,Float32,16,16,16)], Shaders.MatrixShapeRange[],
        false, false, false, Int64)
    legion = DeviceCaps(true, 16, 32, 32, 49152, 1024, 40, 48, [(32,16,16,16), (64,16,16,16), (128,32,16,16), (256,32,32,16)],
        [s(Float16,Float16,16,16,16), s(Float16,Float16,16,8,16), s(Float16,Float16,16,8,8),
         s(Float16,Float32,16,16,16), s(Float16,Float32,16,8,16), s(Float16,Float32,16,8,8),
         s(UInt8,UInt32,16,16,32), s(Int8,Int32,16,16,32)],
        [r(Float16,Float16,16,16,16), r(Float16,Float32,16,16,16), r(UInt8,UInt32,16,16,32), r(Int8,Int32,16,16,32)],
        false, false, false, Int64)
    rocm = DeviceCaps(true, 16, 32, 32, 65536, 1024, 20, 32, NTuple{4,Int}[], [s(Float16,Float32,16,16,16)],
        Shaders.MatrixShapeRange[], true, true, true, Int64)
    return (; hp, legion, rocm)
end

"A device of recorded facts: selection asks it nothing else."
mutable struct RecordedDevice <: Mantle.Device
    caps::DeviceCaps
end
Mantle.caps(d::RecordedDevice) = d.caps
Mantle.devicename(::RecordedDevice) = "recorded device"

"A matrix of strides and an offset: host selection reads no element."
struct RecordedMatrix{T} <: AbstractMatrix{T}
    dims::Tuple{Int,Int}
    strides::Tuple{Int,Int}
    offset::Int
end
RecordedMatrix{T}(dims; strides = (1, dims[1]), offset = 1) where {T} = RecordedMatrix{T}(dims, strides, offset)
Base.size(a::RecordedMatrix) = a.dims
Base.getindex(::RecordedMatrix, i...) = error("host selection reads no operand data")
Mantle.gemmstrides(a::RecordedMatrix) = (a, a.offset, a.strides...)
Mantle.basealignment(::RecordedMatrix) = 16
"A row-major matrix of `dims`."
rowmajor(::Type{T}, dims) where {T} = RecordedMatrix{T}(dims; strides = (dims[2], 1))

"""A tile of `STM x STN` atoms `AT` in `WM x WN` subgroups, `KA` atoms deep, with the
lanes the facts give the atom."""
testtile(AT, STM, STN, WM, WN, KA; exact = true, facts) =
    MB.GemmTile{AT,STM,STN,WM,WN,KA,AT <: MB.Cooperative ? facts.coopmatsubgroup : MB.atom_lanes(AT),exact,Int32}

"""The derivation's plan of `tile` on `facts` (layouts by its contract's rule, pipeline by
[`MB.pipeline_rule`](@ref) from `stages`, `(depth, store_stage)` in the contract's order),
for inputs `Ta`, `Tb` of `layouts`."""
function testplan(tile, facts; Ta = MB.atomof(tile) <: MB.Cooperative ? Float16 : Float32, Tb = Ta, Tc = Float32,
                  layouts = (:r, :k), stages = nothing, contract = nothing, guarded_output = false)
    c = something(contract, MB.atomof(tile) <: MB.OuterProduct ? MB.ScalarOperands() : MB.StridedOperands())
    op = MB.GemmOperation(MB.bm(tile), MB.bn(tile), 4MB.bk(tile), Ta, Tb, Tc, layouts, guarded_output)
    defaults = MB.pipeline_defaults(c)
    MB.build(MB.tile_spec(tile, c, op, facts; stages = stages === nothing ? defaults : (stages..., defaults[3]), layouts), op)
end

"""A plan of `tile` with an explicit `pipeline` (`(depth, store_stage, operand_slots)`, in
`order`, by default Tensile's, the order these plans were written for) and tile order: the
derivation's padded layouts for its contract, a pipeline no rule chose."""
testplan(tile, pipeline::Tuple; Ta = MB.atomof(tile) <: MB.Cooperative ? Float16 : Float32, Tb = Ta, layouts = (:r, :k),
         contract = MB.atomof(tile) <: MB.OuterProduct ? MB.ScalarOperands() : MB.StridedOperands(), group = 8, stagger = 0,
         order = :tensile) =
    MB.derived_plan(tile, contract, Val(layouts), Ta, Tb,
        MB.PipelinePlan(; depth = pipeline[1], store_stage = pipeline[2], phases = MB.params(tile).KA, operand_slots = pipeline[3], order),
        MB.TraversalPlan(; group, stagger, stagger_stride = stagger == 0 ? 0 : 256), Val(true))

"""Tensile's WMMA solutions with mapped operands, the plans `reference_plan` built before the
derivation: K16 (solution 55) or K32 (99) through one buffer, K32 through two (71); one
operand slot; register prefetch where exact. Tile order and K stagger as those solutions."""
function knownplan(; depth = 32, buffers = 1, group = buffers == 2 ? 1 : 8, stagger = (depth, buffers) == (32, 1) ? 32 : 0,
                   exact = true, slots = 1)
    tile = MB.GemmTile{MB.Coop,4,4,2,2,depth ÷ 16,32,exact,Int32}
    pipeline = exact ? (buffers == 1 ? (1, 1, slots) : (buffers - 1, 0, slots)) : (0, 1, depth ÷ 16)
    testplan(tile, pipeline; contract = MB.MappedOperands(), group, stagger)
end

"Whether a plan's workgroup and shared memory fit the facts."
fits(plan, facts) = MB.shared_bytes(plan) <= facts.sharedbudget && MB.wgsize(MB.plan_tile(plan)) <= facts.workgrouplimit
end
