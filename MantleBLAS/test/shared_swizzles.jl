module SharedSwizzleTests
using Test
import Mantle
import MantleBLAS as MB

# The shared accesses of a register-tile configuration's generated code, as the byte
# addresses of each wave's lanes (16-byte vectors), following fragments.jl and staging.jl.
splitidx(i, n) = (i % n, i ÷ n)
function register_tile_accesses(cfg)
    p = MB.params(cfg); AT = p.AT; sw = MB.sharedwidth(cfg); WG = MB.wgsize(cfg)
    lanes = MB.lanes(AT); rows = MB.lane_rows(AT)
    la, lb = MB.shared_layout(cfg, Val(:A)), MB.shared_layout(cfg, Val(:B))
    accesses = Vector{Int}[]
    for s in 0:p.WM*p.WN-1, kt in 1:p.KA
        am = (s % p.WM) * p.STM * MB.atom_m(AT); an = (s ÷ p.WM) * p.STN * MB.atom_n(AT)
        lane(f) = [16 * f(splitidx(l, rows)...) for l in 0:lanes-1]
        if AT <: MB.FMA
            TM, TN = AT.parameters
            for i in 1:p.STM, t in 1:TM
                push!(accesses, lane((lr, lc) -> la((am + (i-1)*8TM + lr + 8(t-1), kt-1))))
            end
            for j in 1:p.STN, u in 1:TN
                push!(accesses, lane((lr, lc) -> lb((an + (j-1)*8TN + lc*TN + u-1, kt-1))))
            end
        else
            TM, TN = AT.parameters[1], AT.parameters[2]
            for i in 1:p.STM, t in 1:4:TM
                push!(accesses, lane((lr, lc) -> la(((am + (i-1)*MB.atom_m(AT) + lr*TM) ÷ 4 + (t-1) ÷ 4, kt-1))))
            end
            for j in 1:p.STN, u in 1:4:TN
                push!(accesses, lane((lr, lc) -> lb(((an + (j-1)*MB.atom_n(AT) + lc*TN) ÷ 4 + (u-1) ÷ 4, kt-1))))
            end
        end
    end
    # Staging stores of one shared vector per thread and copy, threads walking either way.
    for (op, layout) in ((:A, la), (:B, lb)), cont in (:r, :k)
        R = op === :A ? MB.bm(cfg) : MB.bn(cfg); vd = MB.vecdim(cfg, Val(op))
        nr, nk = vd === :k ? (R, MB.bk(cfg) ÷ sw) : (R ÷ sw, MB.bk(cfg))
        for rep in 0:nr*nk÷WG-1
            push!(accesses, [begin
                vr, vk = cont === :r ? splitidx(t + rep*WG, nr) : reverse(splitidx(t + rep*WG, nk))
                16 * layout((vr, vk))
            end for t in 0:WG-1])
        end
    end
    accesses
end
worst(accesses) = maximum(a -> MB.bank_conflicts(a, 16), accesses)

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
    @testset "register tiles: swizzled rows replace padding" begin
        caps = Mantle.DeviceCaps(false, 0, 64, 64, 65536, 1024, 20, 32)
        tiles = filter(c -> !(MB.atomof(c) <: MB.Cooperative), MB.tuningcandidates(caps, Float32, Float32))
        # Tuning measures the padded tiles; their swizzled twins are built explicitly.
        @test !any(c -> MB.params(c).PAD isa NTuple{2,MB.Swizzle}, tiles)
        swizzled = filter(c -> c !== nothing && MB.fitsdevice(c, caps, Float32) && MB.legal(c, Float32),
                          [MB.swizzled_rows(c) for c in tiles if any(>(0), MB.params(c).PAD)])
        @test !isempty(swizzled)
        for c in swizzled
            p = MB.params(c)
            padded = MB.Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,(1,1),p.EXACT,p.G,p.I,p.PIPE}
            @test MB.swizzled_rows(padded) === c
            @test MB.legal(c, Float32) && MB.smem_bytes(c) < MB.smem_bytes(padded)
            # Every access the padded tile serves without conflict the swizzled one does
            # too, and none worse: the swizzle replaces the padding.
            sa, pa = register_tile_accesses(c), register_tile_accesses(padded)
            @test all(MB.bank_conflicts(s, 16) <= MB.bank_conflicts(q, 16) for (s, q) in zip(sa, pa))
            @test worst(sa) <= worst(pa)
            # Without either, rows of a power-of-two length collide (4- to 8-way).
            unpadded = MB.Config{p.AT,p.STM,p.STN,p.WM,p.WN,p.KA,(0,0),p.EXACT,p.G,p.I,p.PIPE}
            @test worst(register_tile_accesses(unpadded)) > worst(sa)
            # The tile's vectors stay a permutation within the unpadded tile.
            for op in (:A, :B)
                l = MB.shared_layout(c, Val(op))
                @test sort([l(i) for i in 0:MB.layout_size(l)-1]) == 0:MB.smem_len(c, op)-1
            end
            # Swizzles permute single vectors: staging two vectors per copy (fp16 inputs
            # into fp32 tiles) has no lowering, and matrix loads none at all.
            @test !MB.legal(c, Float16) && MB.legal(c, Float16; wide=false)
        end
        @test !MB.legal(MB.Config{MB.Coop,4,4,2,2,2,(MB.Swizzle(3,0,3),MB.Swizzle(3,0,3)),true,8,Int32,1}, Float16)
        @test MB.swizzled_rows(MB.Config{MB.FMA{2,2},2,2,2,2,3,(1,1),true,8,Int32,1}) === nothing
        # The row swizzle: 8 consecutive rows of a power-of-two row length get 8 units.
        for units in (1, 2, 4, 8, 16, 32), unit in (1, 8)
            sw = MB.row_swizzle(units, unit)
            tile = MB.composition(sw, MB.Layout((64, units * unit), (units * unit, 1)))
            @test all(c -> MB.bank_conflicts([(16 ÷ unit) * tile((r, c * unit)) for r in 0:63], 16) == 1, 0:units-1)
        end
    end
    @testset "reference recipes: swizzled shared B replaces padding" begin
        # Tuning measures padded shared B only.
        @test !any(p -> p.copy_b.destination isa MB.ComposedLayout{<:MB.Swizzle}, MB.reference_candidates())
        for (depth, buffers) in ((16, 1), (32, 1), (32, 2))
            q = MB.reference_plan(; depth, buffers, stagger=0, swizzled_b=true)
            p = MB.reference_plan(; depth, buffers, stagger=0)
            @test MB.validate_plan(q)
            @test MB.plan_storage(q) == (128depth, 128depth) && MB.recipe_shared_bytes(q) < MB.recipe_shared_bytes(p)
            @test q.copy_b.destination.outer === (depth == 16 ? MB.Swizzle(2,3,3) : MB.Swizzle(3,3,3))
            # Fragment row reads (16 bytes, rows in lane order) and the copy's stores are
            # conflict-free, as with padding.
            for plan in (q, p)
                operand = MB.operand_memory_layout(plan, :B)
                @test all(MB.bank_conflicts(2 .* [operand((r, 8c, w, f, k)) for r in 0:15], 16) == 1
                          for c in 0:1, w in 0:1, f in 0:3, k in 0:depth÷16-1)
                b = plan.copy_b; width = MB.copy_width(b)
                @test all(MB.bank_conflicts(2 .* [MB.destination_offset(b, t, 0, r) for t in 0:127], 2width) == 1 for r in 0:3)
            end
            # The swizzle moves a row's units differently per repetition: no uniform
            # repetition offsets, so B addresses its repetitions per lane.
            @test MB.copy_repetitions(q.copy_b) === MB.LaneRepetitions()
            @test MB.copy_repetitions(q.copy_a) === MB.copy_repetitions(p.copy_a)
        end
    end
    @testset "swizzled shared B preserves the logical product" begin
        for depth in (16, 32)
            plan = MB.reference_plan(; depth, stagger=0, swizzled_b=true)
            a = [Float32(mod(3m + 5k, 17) - 8) / 16 for m in 0:127, k in 0:depth-1]
            b = [Float32(mod(7k + 11n, 19) - 9) / 16 for k in 0:depth-1, n in 0:127]
            la, lb = plan.copy_a.destination, plan.copy_b.destination
            sa = zeros(Float32, MB.storage_extent(la)); sb = zeros(Float32, MB.storage_extent(lb))
            # Store through the copies' ownership, as the kernel does.
            for t in 0:127, r in 0:3, v in 0:MB.copy_width(plan.copy_a)-1
                m, k = plan.copy_a.map(t, v, r); sa[MB.destination_offset(plan.copy_a, t, v, r)+1] = a[m+1, k+1]
                n, k = plan.copy_b.map(t, v, r); sb[MB.destination_offset(plan.copy_b, t, v, r)+1] = b[k+1, n+1]
            end
            ca, cb = MB.operand_memory_layout(plan, :A), MB.operand_memory_layout(plan, :B)
            out = MB.output_map_type(plan.matrix, Int64)
            actual = zeros(Float32, 128 * 128)
            for wave in 0:3, i in 0:3, j in 0:3
                physical = zeros(Float32, 16, 16)
                for phase in 0:depth÷16-1
                    ma = MB.MatrixMemoryMap(ca, (Int32(wave % 2), Int32(i), Int32(phase)), Int32(0))
                    mb = MB.MatrixMemoryMap(cb, (Int32(wave ÷ 2), Int32(j), Int32(phase)), Int32(0))
                    for c in 0:15, r in 0:15, k in 0:15
                        physical[r+1, c+1] = muladd(sb[mb(r, k)+1], sa[ma(k, c)+1], physical[r+1, c+1])
                    end
                end
                cm = out(0, 0, wave % 2, wave ÷ 2, i, j, 0, 1, 128)
                for c in 0:15, r in 0:15; actual[cm(r, c)+1] = physical[r+1, c+1]; end
            end
            @test reshape(actual, 128, 128) == a * b
        end
    end
end

end
