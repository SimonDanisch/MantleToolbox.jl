module TraversalTests
using Test
import Shaders
import MantleBLAS as B
import KernelInterface as KI
import Mantle
using ..TestSupport

# Independent source reference: pinned Tensile ContractionSolution.cpp170–195
# and KernelWriterAssembly.py6355–6435; see reference-k-stagger.txt provenance.
function cpu()
    @testset "Exact K-stagger source order" begin
        traversal=B.TraversalPlan(group=8,stagger=32,stagger_stride=256)
        @test B.stagger_step(traversal,32,2)==4
        # The shipped gfx1151 library's K16 solution 38 (SU32, SUS256) has staggerStrideShift 3.
        @test B.stagger_step(traversal,16,2)==8
        @test B.stagger_step(B.TraversalPlan(stagger=32,stagger_stride=257),32,2)==8
        @test_throws B.UnsupportedPlan B.stagger_step(B.TraversalPlan(stagger=3,stagger_stride=256),32,2)
        @test_throws B.UnsupportedPlan B.stagger_step(B.TraversalPlan(stagger=32,stagger_stride=32),32,2)
        cases=((0,0),(32,0),(64,0),(96,0),(128,0),(256,1),(512,3),
               (1024,7),(1120,7),(2048,15),(3584,15),(4096,31))
        # A 256-byte stride is 4 K32 or 8 K16 tiles: the same masks and K rotations.
        for I in (Int32,Int64), (depth,step) in ((32,4),(16,8)), (K,mask) in cases
            @test B.stagger_mask(Val(32),Val(step),I(K÷depth))==I(mask)
            for tile_m in 0:63
                rotation=B.stagger_offset(Val(32),Val(step),I(K÷depth),I(tile_m),I(depth))
                @test rotation==I((tile_m & mask)*128)
                order=[B.rotate_k(I(k),I(0),I(K),rotation) for k in 0:depth:K-1]
                # Modulo is the independent mathematical reference, including
                # non-power-of-two tile counts. Production avoids overflowing add.
                expected=[I(mod(big(k)+(tile_m & mask)*128,K)) for k in 0:depth:K-1]
                @test order==expected
                @test sort(order)==I.(collect(0:depth:K-1))
                @test all(k->0<=k<K && k%depth==0,order)
            end
        end
        # A near-limit coordinate would overflow Int32 if rotation were added
        # before the wrap subtraction. Include nonzero starts for the helper's
        # arithmetic contract; public split traversal remains explicitly rejected.
        for I in (Int32,Int64)
            stop=I(typemax(I)-31)
            @test B.rotate_k(stop-I(32),I(0),stop,I(128))==I(96)
            start=I(1024); limit=I(2048)
            @test all(k->B.rotate_k(I(k),start,limit,I(384))==start+mod(I(k)-start+I(384),limit-start),1024:32:2016)
        end
    end
    @testset "Postmapping M tile determines stagger" begin
        # Independent grouped tile enumeration includes a partial final group.
        # Columns sharing a logical M tile must share their source rotation.
        for ntiles in (2,8,11)
            coords=[(m,n) for first in 0:8:ntiles-1 for m in 0:3 for n in first:min(first+7,ntiles-1)]
            @test Set(coords)==Set((m,n) for m in 0:3,n in 0:ntiles-1)
            orders=map(coords) do (m,n)
                offset=B.stagger_offset(Val(32),Val(4),Int32(16),Int32(m),Int32(32))
                [B.rotate_k(Int32(k),Int32(0),Int32(512),offset) for k in 0:32:511]
            end
            @test all(first(orders[i])==128*coords[i][1] for i in eachindex(coords))
            @test all(orders[i]==orders[j] for i in eachindex(coords),j in eachindex(coords) if coords[i][1]==coords[j][1])
        end
        # Read-only emitter audit: traversal_setup receives `bi`, after the
        # shared gemm_body tile mapping; the common read_global callback applies
        # traversal_source_k to both operands. GPU cases exercise that wiring.
        @test B.validate_plan(knownplan(depth=32))
        @test B.validate_plan(knownplan(depth=32,stagger=0))
        @test_throws B.UnsupportedPlan B.validate_plan(knownplan(depth=32,stagger=3))
    end
    # Every exact plan's K loop reads source K through the traversal: rocBLAS's K16 solution
    # 38 (1024x1024x4096 on gfx1151) is the K16 one-buffer recipe with tile order 1 and K
    # stagger 32. A guarded tile's residue block at the end of K refuses a rotation.
    @testset "K stagger on every exact plan" begin
        for (depth,buffers) in ((16,1),(32,1),(32,2))
            plan=knownplan(;depth,buffers,group=1,stagger=32)
            @test B.validate_plan(plan)
            body=string(B.gemm_body(plan,true,true,true,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false))
            @test occursin("rotate_k",body) && occursin("krotation",body)
        end
        @test !occursin("rotate_k",string(B.gemm_body(knownplan(depth=16,stagger=0),
            true,true,true,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false)))
        tile=B.GemmTile{B.Coop,4,4,2,2,1,32,true,Int32}
        opaque=testplan(tile,(1,1,1);group=2,stagger=32)
        @test B.validate_plan(opaque)
        @test occursin("rotate_k",string(B.gemm_body(opaque,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32},:r,:k,true,true,false,Float16,Float16,false)))
        @test_throws B.UnsupportedPlan B.validate_plan(testplan(B.guardedtile(tile),(0,1,1);group=2,stagger=32))
    end
end

"Run stagger-specific product cases through the maintained mapped GEMM checker."
function gpu(d,checkcase)
    qualified=Mantle.caps(d).mapped_matrix &&
        Mantle.supports(Mantle.caps(d),Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
    @testset "Exact K-stagger backend $(typeof(d))" begin
        if !qualified
            @test_skip qualified
            return nothing
        end
        @testset "K$depth $buffers-buffer" for (depth,buffers,group) in ((32,1,8),(16,1,8),(16,1,1),(32,2,1))
            plan=knownplan(;depth,buffers,group,stagger=32)
            @testset "zero K" checkcase(d,plan,(128,128,0))
            @testset "multiple rotated M tiles K=$k" for k in (256,512,1120)
                checkcase(d,plan,(512,256,k);ta=k==1120,tb=k==1120,
                    output=k==256 ? Float16 : Float32)
            end
            # Eleven N tiles exercise a full G8 group and a final short group of3.
            @testset "short final tile group" checkcase(d,plan,(512,1408,512))
            @testset "non-power-of-two large K" checkcase(d,plan,(512,256,3584))
        end
    end
    nothing
end
end
