# Capabilities of DNNKernels fixed 16-wide matrix kernels.
using Test, DNNKernels
import Mantle

const DKG = DNNKernels
const CAPS16 = Mantle.DeviceCaps(true, 16, 32, 32, 32768, 1024, 48, 32)
const CAPS8 = Mantle.DeviceCaps(CAPS16; tile=8)
const CAPS0 = Mantle.DeviceCaps(CAPS16; coopmat=false, tile=0)

@testset "the gate itself" begin
    @test DKG.coopmatkernels(CAPS16)
    # No tile of the right width, or no matrices at all: no on every build.
    @test !DKG.coopmatkernels(CAPS8)
    @test !DKG.coopmatkernels(CAPS0)
    # Wave64 is not the question — the staged GEMM runs on RDNA 3.5 — the TILE is.
    @test DKG.coopmatkernels(Mantle.DeviceCaps(CAPS16; subgroup = 64,
                                               coopmatsubgroup = 64))
end

@testset "every planner declines an 8-wide device" begin
    # A `Buffer{Float16,2}` and not an eltype: `densematrix` asks about the ARRAY
    # type, and a graph resource is one of the forms it accepts. No device needed.
    B2 = Mantle.Buffer{Float16,2}
    for caps in (CAPS8, CAPS0)
        @test !DKG.coopmatkernels(caps)
        p = DKG.mm_coopmat_plan(caps, Float16, B2, B2, (256, 256), (256, 256))
        @test p isa DKG.Decline && p.reason === :nocoopmat
    end

    @test DKG.mm_coopmat_plan(CAPS16, Float16, B2, B2, (256, 256), (256, 256)) isa DKG.MMCoopMatPlan
end
