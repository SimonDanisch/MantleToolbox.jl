module GridDivisionTests
using Test, Random, Mantle
import MantleBLAS as MB
using ..TestSupport

# A launch divides its workgroup index into a split and an output tile by run-time
# divisors (`MB.grid_tile`), the matrix-vector kernels into a split and a row block, and the
# split-K reduction its element into a row and a column. Julia's integer division checks
# its divisor for zero and overflow and throws, and Lava guards every store after a
# possible throw with a branch: on 2026-12-09 the exact twin of guarded_edges.jl entered
# structurization with 262 conditional branches, 19 without the divisions. The host builds
# each divisor's multiplier and shift (`Mantle.FastDiv32`), the kernel multiplies
# (`MB.griddivrem`). A wrong quotient is a wrong output tile, so it is checked against
# `divrem` over the domain the host admits: dividends 0:typemax(Int32), divisors
# 1:typemax(Int32) (`MB.grid_divisors`).

"Dividends at the edges of `d`'s quotients and of 0:typemax(Int32)."
function edge_dividends(d::Int64)
    top = Int64(typemax(Int32))
    q = top ÷ d
    ns = Int64[0, 1, 2, top, top - 1, top - d, q * d, q * d - 1, q * d + 1]
    for k in 1:3
        append!(ns, (k * d - 1, k * d, k * d + 1))
    end
    for k in 0:31
        append!(ns, (Int64(1) << k) .+ (-1:1))
    end
    unique!(filter!(n -> 0 <= n <= top, ns))
end

"Divisors at the edges of 1:typemax(Int32): small ones, powers of two and their neighbours,
powers of three, the top."
edge_divisors() = unique!(filter!(d -> 1 <= d <= typemax(Int32),
    vcat(1:64, [(Int64(1) << k) + o for k in 1:31 for o in -1:1], [Int64(3)^k for k in 1:19], typemax(Int32) .- (0:3))))

"The pairs `(n, d)` where `MB.griddivrem` differs from `divrem`."
function mismatches(pairs)
    wrong = Tuple{Int64,Int64}[]
    for (n, d) in pairs
        MB.griddivrem(Int32(n), Mantle.FastDiv32(Int32(d))) == divrem(Int32(n), Int32(d)) || push!(wrong, (n, d))
    end
    wrong
end

"Every dividend of `window` below the top of the domain, for each of `divisors`."
function top_window_mismatches(divisors, window)
    top = Int64(typemax(Int32))
    wrong = 0
    for d in divisors
        f = Mantle.FastDiv32(Int32(d))
        for n in top-window:top
            MB.griddivrem(Int32(n), f) == divrem(Int32(n), Int32(d)) || (wrong += 1)
        end
    end
    wrong
end

"The tile mapping before fast division: `divrem` by the split's tiles, the group's tiles and
the group's width."
function reference_tile(g, nbm, nbn, G)
    sp, blk = divrem(g, nbm * nbn)
    grp, r = divrem(blk, G * nbm)
    first = grp * G
    bi, bjr = divrem(r, max(1, min(G, nbn - first)))
    (sp, bi, first + bjr)
end

"""Whether `MB.grid_tile` with the host's divisors, as values and as a static shape's
constants, maps the workgroups of an `M x N` product in `splits` onto every split and tile
once, as `reference_tile` does."""
function grid_matches(plan, M, N, splits)
    tile = MB.plan_tile(plan)
    BM, BN, G = MB.bm(tile), MB.bn(tile), MB.traversal_params(plan.traversal).group
    nbm, nbn = cld(M, BM), cld(N, BN)
    divisors = MB.grid_divisors(plan, M, N, splits)
    fast = map(x -> Mantle.FastDiv32(Int32(x)), divisors)
    constant = map(Int32, divisors)
    seen = falses(splits, nbm, nbn)
    for g in 0:splits*nbm*nbn-1
        t = MB.grid_tile(Int32(g), Int32(nbn), fast..., Val(G), Val(splits > 1))
        t == MB.grid_tile(Int32(g), Int32(nbn), constant..., Val(G), Val(splits > 1)) == reference_tile(g, nbm, nbn, G) || return false
        sp, bi, bj = t
        seen[sp+1, bi+1, bj+1] && return false
        seen[sp+1, bi+1, bj+1] = true
    end
    all(seen)
end

lavaarr(T, N = 2) = Mantle.Lava.LavaDeviceArray{T,N}
gemm_args(; T, va = true, vb = true, split = false) =
    Tuple{(split ? lavaarr(Float32, 3) : lavaarr(T)),lavaarr(T),lavaarr(T),Nothing,Val{1},typeof(identity),Val{:r},Val{:k},Val{va},Val{vb},Val{false},Val{split},
          Tuple{ntuple(Returns(Int32), 14)..., ntuple(Returns(Mantle.FastDiv32), 3)...},MB.UnitScale,Float32}

"Lava's SPIR-V of `kern` for `tt` and its integer divisions by a run-time value (a
constant divisor disassembles to a named constant such as `%uint_64`)."
function compiled(kern, tt, group)
    L = Mantle.Lava
    k = L.lava_compile_gpu_from_job(L.lava_kernel_job(kern, tt; workgroup_size = (group, 1, 1)))
    dis = L.disassemble_spirv(k.spirv_bytes)
    divisions = count(l -> (m = match(r"=\s*Op(SDiv|UDiv|SRem|SMod|UMod)\s+\S+\s+\S+\s+(%\S+)", l);
                            m !== nothing && !occursin(r"^%u?(int|long)_", m[2])), eachline(IOBuffer(dis)))
    (; push = k.push_info.push_size, divisions)
end

function cpu()
    @testset "fast grid division equals divrem over the host's domain" begin
        divisors = edge_divisors()
        @test isempty(mismatches([(n, d) for d in divisors for n in edge_dividends(d)]))
        @test top_window_mismatches(divisors, 1 << 16) == 0
        rng = MersenneTwister(57)
        top = Int64(typemax(Int32))
        # Divisors log-uniform over the domain, dividends uniform, and dividends near a
        # multiple of the divisor.
        logdivisor() = clamp(round(Int64, exp2(31 * rand(rng))), 1, top)
        pairs = [(rand(rng, 0:top), logdivisor()) for _ in 1:1_000_000]
        for _ in 1:200_000
            d = logdivisor(); n = rand(rng, 0:top ÷ d) * d + rand(rng, -1:1)
            0 <= n <= top && push!(pairs, (n, d))
        end
        @test isempty(mismatches(pairs))
    end
    caps = recordedcaps().legion
    register = testplan(testtile(MB.register_atom(64),2,2,2,2,8; facts=caps), caps)
    coop = testplan(testtile(MB.Coop,2,2,2,2,2; facts=caps), caps)
    flexible = MB.derived_plan(testtile(MB.Cooperative{32,32,16},1,1,2,2,2; facts=caps), MB.StridedOperands(), Val((:r,:k)),
                               Float16, Float16, coop.pipeline, MB.TraversalPlan(group = 1), Val(true))
    @testset "workgroups map onto every split and tile once" begin
        rng = MersenneTwister(9)
        for plan in (register, coop, flexible)
            tile = MB.plan_tile(plan)
            BM, BN, G = MB.bm(tile), MB.bn(tile), MB.traversal_params(plan.traversal).group
            # Every width of the last column group, one and several row blocks, ragged edges.
            shapes = vcat([(BM * m, BN * (G * 3 + w)) for m in (1, 5) for w in 0:G-1],
                          [(rand(rng, 1:40BM), rand(rng, 1:40BN)) for _ in 1:12])
            @test all(grid_matches(plan, M, N, splits) for (M, N) in shapes for splits in (1, 3))
        end
    end
    @testset "the host checks the division's domain" begin
        plan = register; BM, BN = MB.bm(MB.plan_tile(plan)), MB.bn(MB.plan_tile(plan))
        @test MB.traversal_params(plan.traversal).group == 8
        @test MB.grid_divisors(plan, 3BM, 13BN, 2) == (39, 24, 5)
        # An empty grid runs no workgroup; its divisors are 1.
        @test MB.grid_divisors(plan, 0, 5BN, 1) == (1, 1, 5)
        @test MB.grid_divisors(plan, 3BM, 0, 1) == (1, 24, 8)
        # Grid indices past typemax(Int32) are outside it: 2^30 tiles in one split, not two.
        @test MB.grid_divisors(plan, (1 << 15) * BM, (1 << 15) * BN, 1) == (1 << 30, 8 << 15, 8)
        @test_throws ArgumentError MB.grid_divisors(plan, (1 << 15) * BM, (1 << 15) * BN, 2)
    end
    @testset "kernels have no integer division or throw by run-time values" begin
        # Lava gives a compute kernel's push constants a second word, the exception flag's
        # address, only when something in it can throw: 8 bytes means nothing does.
        guarded = testplan(MB.guardedtile(MB.plan_tile(register)), caps)
        group(p) = MB.wgsize(MB.plan_tile(p))
        kernels = [
            ("exact register tile", MB.GemmKernel{register,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), gemm_args(T = Float32), group(register)),
            ("exact cooperative-matrix tile", MB.GemmKernel{coop,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), gemm_args(T = Float16), group(coop)),
            ("guarded split register tile", MB.GemmKernel{guarded,false,false,false,Int64,Tuple{UInt32,UInt32,UInt32}}(), gemm_args(T = Float32, va = false, vb = false, split = true), group(guarded)),
            ("split-K reduction", MB.splitk_reduce!, Tuple{lavaarr(Float32),lavaarr(Float32, 3),Nothing,Val{1},typeof(identity),Mantle.FastDiv32,
                                                         Int32,Int32,Int32,Int32,Int32,Float32,Float32}, 256),
            ("split matrix-vector", MB.gemv_kernel!, Tuple{lavaarr(Float32, 3),lavaarr(Float32),lavaarr(Float32),Val{256},
                                                          ntuple(Returns(Int32), 7)...,Mantle.FastDiv32}, 256),
            ("local matrix-vector", MB.gemv_local_kernel!, Tuple{lavaarr(Float32),lavaarr(Float32),lavaarr(Float32),Nothing,typeof(identity),
                                                                MB.LocalGemv{8,32,8},ntuple(Returns(Int32), 8)...,Float32,Float32}, 256)]
        for (name, kern, tt, group) in kernels
            k = compiled(kern, tt, group)
            @test (name, k.push, k.divisions) == (name, 8, 0)
        end
    end
end

end
