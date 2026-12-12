using Test, DNNKernels
import Mantle

const DKG = DNNKernels
const CAPS16 = Mantle.DeviceCaps(true, 16, 32, 32, 32768, 1024, 48, 32)
const CAPS8 = Mantle.DeviceCaps(CAPS16; tile=8)
const CAPS0 = Mantle.DeviceCaps(CAPS16; coopmat=false, tile=0)

@testset "fixed-width cooperative-matrix kernels" begin
    @test DKG.coopmatkernels(CAPS16)
    @test DKG.coopmatkernels(Mantle.DeviceCaps(CAPS16; subgroup=64, coopmatsubgroup=64))
    B2 = Mantle.Buffer{Float16,2}
    for caps in (CAPS8, CAPS0)
        @test !DKG.coopmatkernels(caps)
        p = DKG.mm_coopmat_plan(caps, Float16, B2, B2, (256, 256), (256, 256))
        @test p isa DKG.Decline && p.reason === :nocoopmat
        @test DKG.flashcm_tiling(caps, 64, 1024, 1024) === nothing
    end
    @test DKG.mm_coopmat_plan(CAPS16, Float16, B2, B2, (256, 256), (256, 256)) isa
          DKG.MMCoopMatPlan
    @test DKG.flashcm_tiling(CAPS16, 64, 1024, 1024) !== nothing
end
