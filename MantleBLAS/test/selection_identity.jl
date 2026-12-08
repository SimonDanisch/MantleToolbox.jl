module SelectionIdentityTests
using Test, MantleBLAS, Mantle, Shaders
import MantleBLAS as MB
using MantleBLAS: Config, Cooperative, FMA, OuterProduct, Pipeline, OperandLayouts
using Mantle: DeviceCaps, MatrixShape

# `Mantle.caps` of the gfx1151 (RADV) and RTX 3070 Laptop (NVIDIA) devices.
function recordedcaps()
    s(ab, acc, m, n, k) = MatrixShape(ab, acc, m, n, k, Shaders.SubgroupScope())
    r(ab, acc, m, n, k) = Shaders.MatrixShapeRange(s(ab, acc, m, n, k), 1024)
    hp = DeviceCaps(true, 16, 64, 32, 65536, 1024, 40, 32, NTuple{4,Int}[],
        [s(UInt8,UInt32,16,16,16), s(UInt8,Int32,16,16,16), s(UInt8,Int32,16,16,16), s(UInt8,UInt32,16,16,16),
         s(UInt8,Int32,16,16,16), s(UInt8,Int32,16,16,16), s(Int8,UInt32,16,16,16), s(Int8,Int32,16,16,16),
         s(Int8,Int32,16,16,16), s(Int8,UInt32,16,16,16), s(Int8,Int32,16,16,16), s(Int8,Int32,16,16,16),
         s(Float16,Float16,16,16,16), s(Float16,Float32,16,16,16)], Shaders.MatrixShapeRange[])
    legion = DeviceCaps(true, 16, 32, 32, 49152, 1024, 40, 48, [(32,16,16,16), (64,16,16,16), (128,32,16,16), (256,32,32,16)],
        [s(Float16,Float16,16,16,16), s(Float16,Float16,16,8,16), s(Float16,Float16,16,8,8),
         s(Float16,Float32,16,16,16), s(Float16,Float32,16,8,16), s(Float16,Float32,16,8,8),
         s(UInt8,UInt32,16,16,32), s(UInt8,Int32,16,16,32), s(UInt8,Int32,16,16,32), s(Int8,Int32,16,16,32), s(Int8,Int32,16,16,32),
         s(UInt8,UInt32,16,8,32), s(UInt8,Int32,16,8,32), s(UInt8,Int32,16,8,32), s(Int8,Int32,16,8,32), s(Int8,Int32,16,8,32)],
        [r(Float16,Float16,16,16,16), r(Float16,Float32,16,16,16), r(UInt8,UInt32,16,16,32), r(Int8,Int32,16,16,32)])
    return (; hp, legion)
end

# What `chooseexecution` chose at 4d1afe02, when it filtered and sorted the candidate
# configuration types on every call: (caps, input and output type, M x N x K, guarded
# output, input layouts) => (config, splits).
recordedchoices() = [
    (:hp, Float32, (64, 64, 8192), false, (:r, :k)) => (Config{FMA{2,2},1,1,2,2,8,(1,1),true,8,Int32,1}, 8),
    (:hp, Float32, (512, 512, 512), false, (:r, :k)) => (Config{OuterProduct{4,4,8,8},2,1,2,2,16,(1,1),true,8,Int32,1}, 3),
    (:hp, Float32, (1024, 1024, 1024), false, (:r, :k)) => (Config{OuterProduct{4,4,8,8},2,1,2,2,16,(1,1),true,8,Int32,1}, 1),
    (:hp, Float32, (4096, 4096, 4096), false, (:r, :k)) => (Config{OuterProduct{4,8,8,8},2,1,2,2,16,(1,1),true,8,Int32,1}, 1),
    (:hp, Float32, (1000, 999, 77), false, (:r, :k)) => (Config{FMA{4,4},2,2,2,2,8,(1,1),false,8,Int32,1}, 1),
    (:hp, Float32, (33, 4096, 4096), false, (:r, :k)) => (Config{FMA{4,2},2,2,2,2,8,(1,1),false,8,Int32,1}, 2),
    (:hp, Float32, (4096, 33, 128), false, (:r, :k)) => (Config{FMA{2,4},2,2,2,2,8,(1,1),false,8,Int32,1}, 1),
    (:hp, Float16, (64, 64, 8192), false, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,1}, 8),
    (:hp, Float16, (512, 512, 512), false, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,true}}, 1),
    (:hp, Float16, (1024, 1024, 1024), false, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,true}}, 1),
    (:hp, Float16, (4096, 4096, 4096), false, (:r, :k)) => (Config{Cooperative{16,16,16},4,4,2,2,2,(0,1),true,4,Int32,Pipeline{1,true,false}}, 1),
    (:hp, Float16, (1000, 999, 77), false, (:r, :k)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:hp, Float16, (33, 4096, 4096), false, (:r, :k)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,1}, 2),
    (:hp, Float16, (4096, 33, 128), false, (:r, :k)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:legion, Float32, (64, 64, 8192), false, (:r, :k)) => (Config{FMA{2,2},1,1,2,2,8,(1,1),true,8,Int32,1}, 8),
    (:legion, Float32, (512, 512, 512), false, (:r, :k)) => (Config{OuterProduct{4,4,8,8},1,2,2,2,16,(1,1),true,8,Int32,2}, 1),
    (:legion, Float32, (1024, 1024, 1024), false, (:r, :k)) => (Config{OuterProduct{4,4,8,4},2,2,2,2,16,(1,1),true,8,Int32,Pipeline{1,false,true}}, 1),
    (:legion, Float32, (4096, 4096, 4096), false, (:r, :k)) => (Config{OuterProduct{4,8,8,4},2,2,2,2,16,(1,1),true,8,Int32,Pipeline{1,false,true}}, 1),
    (:legion, Float32, (1000, 999, 77), false, (:r, :k)) => (Config{FMA{4,4},2,2,2,2,8,(1,1),false,8,Int32,1}, 1),
    (:legion, Float32, (33, 4096, 4096), false, (:r, :k)) => (Config{FMA{4,2},2,2,2,2,8,(1,1),false,8,Int32,1}, 2),
    (:legion, Float32, (4096, 33, 128), false, (:r, :k)) => (Config{FMA{2,4},2,2,2,2,8,(1,1),false,8,Int32,1}, 1),
    (:legion, Float16, (64, 64, 8192), false, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,1}, 8),
    (:legion, Float16, (512, 512, 512), false, (:r, :k)) => (Config{Cooperative{32,32,16},1,1,2,2,2,(1,1),true,1,Int32,Pipeline{1,true,true}}, 1),
    (:legion, Float16, (1024, 1024, 1024), false, (:r, :k)) => (Config{Cooperative{32,64,16},1,1,4,1,2,(1,1),true,8,Int32,Pipeline{1,true,true}}, 1),
    (:legion, Float16, (4096, 4096, 4096), false, (:r, :k)) => (Config{Cooperative{64,64,16},1,1,2,2,2,(1,1),true,1,Int32,1}, 1),
    (:legion, Float16, (1000, 999, 77), false, (:r, :k)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:legion, Float16, (33, 4096, 4096), false, (:r, :k)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,1}, 2),
    (:legion, Float16, (4096, 33, 128), false, (:r, :k)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:hp, Float16, (64, 64, 8192), true, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,1}, 8),
    (:hp, Float16, (64, 64, 8192), false, (:k, :r)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,OperandLayouts{1,:k,:r}}, 8),
    (:hp, Float16, (512, 512, 512), true, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(0,1),false,4,Int32,Pipeline{1,true,false}}, 3),
    (:hp, Float16, (512, 512, 512), false, (:k, :r)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(1,1),true,4,Int32,OperandLayouts{Pipeline{1,true,true},:k,:r}}, 1),
    (:hp, Float16, (1024, 1024, 1024), true, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(0,1),false,4,Int32,Pipeline{1,true,false}}, 1),
    (:hp, Float16, (1024, 1024, 1024), false, (:k, :r)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(1,1),true,4,Int32,OperandLayouts{Pipeline{1,true,true},:k,:r}}, 1),
    (:hp, Float16, (4096, 4096, 4096), true, (:r, :k)) => (Config{Cooperative{16,16,16},4,4,2,2,2,(0,1),false,4,Int32,Pipeline{1,true,false}}, 1),
    (:hp, Float16, (4096, 4096, 4096), false, (:k, :r)) => (Config{Cooperative{16,16,16},4,4,2,2,2,(1,1),true,8,Int32,OperandLayouts{Pipeline{1,true,false},:k,:r}}, 1),
    (:hp, Float16, (1000, 999, 77), true, (:r, :k)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:hp, Float16, (1000, 999, 77), false, (:k, :r)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 1),
    (:hp, Float16, (33, 4096, 4096), true, (:r, :k)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,1}, 2),
    (:hp, Float16, (33, 4096, 4096), false, (:k, :r)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 2),
    (:hp, Float16, (4096, 33, 128), true, (:r, :k)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:hp, Float16, (4096, 33, 128), false, (:k, :r)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 1),
    (:legion, Float16, (64, 64, 8192), true, (:r, :k)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,1}, 8),
    (:legion, Float16, (64, 64, 8192), false, (:k, :r)) => (Config{Cooperative{16,16,16},2,2,2,2,2,(2,2),true,8,Int32,OperandLayouts{1,:k,:r}}, 8),
    (:legion, Float16, (512, 512, 512), true, (:r, :k)) => (Config{Cooperative{32,32,16},1,1,2,2,2,(1,1),false,1,Int32,Pipeline{1,true,false}}, 1),
    (:legion, Float16, (512, 512, 512), false, (:k, :r)) => (Config{Cooperative{32,32,16},1,1,2,2,2,(1,1),true,1,Int32,OperandLayouts{Pipeline{1,true,true},:k,:r}}, 1),
    (:legion, Float16, (1024, 1024, 1024), true, (:r, :k)) => (Config{Cooperative{32,64,16},1,1,4,1,2,(1,1),false,8,Int32,Pipeline{1,true,false}}, 1),
    (:legion, Float16, (1024, 1024, 1024), false, (:k, :r)) => (Config{Cooperative{32,64,16},1,1,4,1,2,(1,1),true,8,Int32,OperandLayouts{Pipeline{1,true,true},:k,:r}}, 1),
    (:legion, Float16, (4096, 4096, 4096), true, (:r, :k)) => (Config{Cooperative{16,16,16},4,4,2,2,1,(2,2),false,8,Int32,1}, 1),
    (:legion, Float16, (4096, 4096, 4096), false, (:k, :r)) => (Config{Cooperative{64,64,16},1,1,2,2,2,(1,1),true,1,Int32,OperandLayouts{1,:k,:r}}, 1),
    (:legion, Float16, (1000, 999, 77), true, (:r, :k)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:legion, Float16, (1000, 999, 77), false, (:k, :r)) => (Config{Cooperative{16,16,16},6,4,2,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 1),
    (:legion, Float16, (33, 4096, 4096), true, (:r, :k)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,1}, 2),
    (:legion, Float16, (33, 4096, 4096), false, (:k, :r)) => (Config{Cooperative{16,16,16},3,2,4,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 2),
    (:legion, Float16, (4096, 33, 128), true, (:r, :k)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,1}, 1),
    (:legion, Float16, (4096, 33, 128), false, (:k, :r)) => (Config{Cooperative{16,16,16},3,4,2,2,2,(2,2),false,8,Int32,OperandLayouts{1,:k,:r}}, 1)
]

select(caps, (M, N, K), ::Type{T}, guarded, layouts) where {T} =
    MB.chooseexecution(caps, M, N, K, T, T; Tc=T, layouts, guarded_output=guarded)

function cpu()
    caps = recordedcaps()
    @testset "selection identity" begin
        for ((name, T, shape, guarded, layouts), (config, splits)) in recordedchoices()
            @test select(caps[name], shape, T, guarded, layouts) == ExecutionChoice(config, splits)
        end
    end
    # 4d1afe02 walked each configuration's parameters dynamically and rebuilt the candidate
    # lists per call: on gfx1151 19 to 29 us per selection, 0.8 to 2.8 ms where the general
    # selector ran (2026-12-08), 0.4 to 1.3 us since. What selection allocates now is the
    # boxing of its few dynamic calls, under 1.2 KB, where the candidate lists took 10 to
    # 157 KB.
    @testset "selection is cheap" begin
        for name in (:hp, :legion), T in (Float32, Float16),
            shape in ((64,64,8192), (1024,1024,1024), (1000,999,77)), guarded in (false, true), layouts in ((:r,:k), (:k,:r))
            select(caps[name], shape, T, guarded, layouts)
            @test @allocated(select(caps[name], shape, T, guarded, layouts)) < 4096
            @test minimum(@elapsed(select(caps[name], shape, T, guarded, layouts)) for _ in 1:200) < 5e-6
        end
    end
end
end
