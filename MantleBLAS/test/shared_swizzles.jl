module SharedSwizzleTests
using Test
import Mantle
import MantleBLAS as MB

# Shared memory banks: the model, swizzles in CuTe's definition, and the derived padding.
function cpu()
    @testset "bank conflict model" begin
        # 32 banks of 4 bytes: 16-byte accesses go 8 lanes per phase.
        @test MB.bank_conflicts(16 .* (0:31), 16) == 1
        @test MB.bank_conflicts(128 .* (0:7), 16) == 8
        @test MB.bank_conflicts(zeros(Int, 32), 16) == 1          # one address: a broadcast
        @test MB.bank_conflicts(4 .* (0:31), 4) == 1
        @test MB.bank_conflicts(8 .* (0:31), 4) == 2
        @test MB.bank_conflicts([0, 128, 0, 128, 16, 32, 48, 64], 16) == 2
    end
    @testset "swizzle evaluation keeps CuTe's definition" begin
        for (b, m, s) in ((2,0,3), (3,3,3), (2,3,3), (3,0,5), (1,2,-2))
            sw = MB.Swizzle(b, m, s); y = first(MB.swizzle_masks(sw))
            @test all(o -> sw(o) == xor(o, s >= 0 ? (o & y) >> s : (o & y) << -s), 0:4096)
        end
    end
    @testset "row swizzles free 8 consecutive rows of conflicts" begin
        # The row swizzle: 8 consecutive rows of a power-of-two row length get 8 units.
        for units in (1, 2, 4, 8, 16, 32), unit in (1, 8)
            sw = MB.row_swizzle(units, unit)
            tile = MB.composition(sw, MB.Layout((64, units * unit), (units * unit, 1)))
            @test all(c -> MB.bank_conflicts([(16 ÷ unit) * tile((r, c * unit)) for r in 0:63], 16) == 1, 0:units-1)
        end
    end
    # The derivation pads every affine tile (IREE's 128 bits, CUTLASS SIMT's offset):
    # padded rows of a fragment's 16-byte row reads hit distinct banks.
    @testset "derived padded tiles read fragment rows without conflicts" begin
        for contract in (MB.StridedOperands(), MB.ScalarOperands()), contiguous in (:r, :k), T in (Float16, Float32)
            l = MB.shared_tile(contract, 128, 32, contiguous, T, true)
            stride = sizeof(T) * maximum(MB.layout_stride(l))
            @test MB.bank_conflicts([stride * r for r in 0:15], 16) == 1
            # Unpadded rows of 64 or 256 bytes conflict.
            @test MB.bank_conflicts([stride * r - sizeof(T) * MB.padding_elements(T) * r for r in 0:15], 16) > 1
        end
    end
end

end
