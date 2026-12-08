module CopyAddressTests
using Test, Random, Mantle
import KernelInterface as KI
import MantleBLAS as MB

# Global copy addressing: the UniformBase proof and its BlockBase fallback, and the
# addresses every copy path generates, evaluated on the CPU for both forms.

elements(::Type{T}, v) where {T} = collect(reinterpret(T, [x.value for x in v]))
fetched(::Type{T}, vals) where {T} = reduce(vcat, (elements(T, v) for v in vals))

"""The values one lane's 16- or 8-byte copies of a plan fetch from `X`, by evaluating
the generated copy program, with the elements its coordinate map names."""
function plan_fetch(p, op, address, X, origin, (xr, xk), r0, kf, tid)
    cfg = MB.plan_config(p); I = MB.params(cfg).I; T = eltype(X)
    copy = op === :A ? p.copy_a : p.copy_b
    prog = MB.planned_copy_program(p, op, :r, :vec, T, address, Int64)
    reps = MB.layout_size(copy.map.layout) ÷ (MB.wgsize(cfg) * MB.copy_width(copy))
    W = MB.copy_width(copy) ÷ min(MB.copy_width(copy), MB.sharedwidth(cfg))
    names = [Symbol(op, :vec, :planv, rep, :_, w) for rep in 0:reps-1 for w in 0:W-1]
    s, xo, sr, sk, so = op === :A ? (:A, :ao, :ar, :ac, :tm) : (:B, :bo, :bc, :br, :tn)
    f = Core.eval(MB, :(($s, $xo, $sr, $sk, $so, kf, tid) -> begin
        $(prog.setup)
        $(prog.fetches...)
        ($(names...),)
    end))
    got = fetched(T, Base.invokelatest(f, X, I(origin), I(xr), I(xk), I(r0), I(kf), I(tid)))
    expected = [X[origin + (r0 + r) * xr + (kf + k) * xk]
                for rep in 0:reps-1 for (r, k) in (copy.map(tid, v, rep) for v in 0:MB.copy_width(copy)-1)]
    got, expected
end

"The same for Config staging, from the coordinates its own setup computes."
function config_fetch(cfg, op, address, X, origin, (xr, xk), r0, kf, tid)
    I = MB.params(cfg).I; T = eltype(X); vd = MB.vecdim(cfg, Val(op))
    (; setup, fetches) = MB.staging(cfg, op, vd, :vec, T, address)
    R = op === :A ? MB.bm(cfg) : MB.bn(cfg); V = 16 ÷ sizeof(T)
    reps = R * MB.bk(cfg) ÷ V ÷ MB.wgsize(cfg)
    vals = [Symbol(op, :vec, :v, rep) for rep in 0:reps-1]
    coords = [x for rep in 0:reps-1 for x in (Symbol(op, :vec, :rr, rep), Symbol(op, :vec, :kk, rep))]
    s, xo, sr, sk, so = op === :A ? (:A, :ao, :ar, :ac, :tm) : (:B, :bo, :bc, :br, :tn)
    f = Core.eval(MB, :(($s, $xo, $sr, $sk, $so, kf, tid) -> begin
        $setup
        $(fetches...)
        (($(vals...),), ($(coords...),))
    end))
    v, c = Base.invokelatest(f, X, I(origin), I(xr), I(xk), I(r0), I(kf), I(tid))
    got = reduce(vcat, (fetched(T, x) for x in v))
    expected = [X[origin + (r0 + c[2rep+1] + (vd === :r ? j : 0)) * xr + (kf + c[2rep+2] + (vd === :k ? j : 0)) * xk]
                for rep in 0:reps-1 for j in 0:V-1]
    got, expected
end

# Unit stride along each copy vector, `ld` along the other dimension.
copy_strides(p, op, ld) = MB.copy_access_metadata(op === :A ? p.copy_a : p.copy_b).direction === :r ? (1, ld) : (ld, 1)

function shared_bases(p)
    c(x) = MB.CopyPlan(x.map, x.source, x.destination, MB.GlobalLoad(MB.copy_width(x);
                       alignment_bytes=MB.copy_alignment(x), repetitions=MB.UniformRepetitions()))
    MB.GemmPlan(MB.plan_config(p), c(p.copy_a), c(p.copy_b); matrix=p.matrix, pipeline=p.pipeline,
                traversal=p.traversal, storage_elements=MB.plan_placement(p))
end

const FMA_SHARED = MB.Config{MB.FMA{2,2},2,2,2,2,8,(1,1),true,8,Int32,1}

function cpu()
    @testset "UniformBase proof covers the problem's K extent" begin
        # The 32-bit byte offset of the last element, at the boundary and one past it.
        @test MB.uniform_offsets_fit(1, 2^31, (0, 1), 2)
        @test !MB.uniform_offsets_fit(1, 2^31 + 1, (0, 1), 2)
        @test MB.uniform_offsets_fit(1, 2^30, (0, 1), 4)
        @test !MB.uniform_offsets_fit(1, 2^30 + 1, (0, 1), 4)
        @test MB.uniform_offsets_fit(2^31, 1, (1, 0), 2) && !MB.uniform_offsets_fit(2^31 + 1, 1, (1, 0), 2)
        @test MB.uniform_offsets_fit(128, 0, (1, 1 << 40), 2)
        @test !MB.uniform_offsets_fit(128, 64, (1, -128), 2)
        cfg = MB.Config{MB.Coop,4,4,2,2,1,(0,1),true,2,Int32,MB.Pipeline{1,true,true}}
        p = MB.GemmPlan(cfg)
        access(K, offset=1) = MB.plan_copy_access_static(Val(p.copy_a), (1, 1 << 20), 16, offset, (128, K), Float16)
        # One K block fits 32 bits at any of these K; the whole K extent decides.
        @test access(2048) == (true, true)
        @test access(2049) == (true, false)
        @test access(2048, 2) == (false, false)
        @test MB.copy_address(true, Int64) === MB.UniformBase{Int64}()
        @test MB.copy_address(false, Int32) === MB.BlockBase{Int32}()
    end
    @testset "Generated copy addresses" begin
        two = MB.reference_plan(depth=32, buffers=2)
        uniform = MB.planned_copy_program(two, :A, :r, :vec, Float16, MB.UniformBase{Int64}(), Int64)
        block = MB.planned_copy_program(two, :A, :r, :vec, Float16, MB.BlockBase{Int64}(), Int64)
        fetches(prog) = string(Expr(:block, prog.fetches...))
        # One base per operand before the K loop; fetches only offset it.
        @test occursin("Avecplanbase = pointer(A,", string(uniform.setup))
        @test !occursin("pointer(", fetches(uniform)) && occursin("Avecplanbase", fetches(uniform))
        @test occursin("% UInt32", fetches(uniform)) && occursin("shift_base", fetches(uniform))
        # The fallback forms a pointer per K block and never truncates.
        @test !occursin("planbase", string(block.setup)) && occursin("pointer(A,", fetches(block))
        @test !occursin("UInt32", fetches(block) * string(block.setup))
        # Repetitions of a shared-base copy keep one lane offset.
        @test !occursin("Avecplanlo1", string(uniform.setup))
        # UInt32 sums are exact under the proof even where Int32 products overflow.
        ex = MB.copy_pointer(MB.UniformBase{Int64}(), :base, :X, :origin, (:kf, :xk), ((3, :xr), (-1, :xk)), :lane, 2)
        wide = MB.copy_pointer(MB.BlockBase{Int64}(), :base, :X, :origin, (:kf, :xk), ((3, :xr), (-1, :xk)), :lane, 2)
        f = Core.eval(MB, :((base, lane, kf, xk, xr) -> $ex))
        kf, xk, xr, lane = Int32(3), Int32(1 << 29), Int32(8), UInt32(48)
        truth = Int128(lane) + 2 * (Int128(kf) * xk + 3 * Int128(xr) - xk)
        @test truth < typemax(UInt32) && 2 * Int128(kf) * xk > typemax(Int32)
        base = Ptr{UInt8}(UInt(1) << 40)
        @test UInt(Base.invokelatest(f, base, lane, kf, xk, xr)) - UInt(base) == truth
        # The fallback's lane offsets widen before multiplying: Int32 strides whose
        # element products overflow Int32 still give the true byte offset.
        lanes = Core.eval(MB, :((rr, xr, kk, xk) -> $(MB.lane_offset(MB.BlockBase{Int64}(),
            MB.lane_elements(MB.BlockBase{Int64}(), ((:rr, :xr), (:kk, :xk))), 4))))
        @test Base.invokelatest(lanes, Int32(127), Int32(1), Int32(31), Int32(1 << 26)) == 4 * (127 + 31 * Int64(1) << 26)
        narrow = Core.eval(MB, :((rr, xr, kk, xk) -> $(MB.lane_offset(MB.UniformBase{Int64}(),
            MB.lane_elements(MB.UniformBase{Int64}(), ((:rr, :xr), (:kk, :xk))), 4))))
        @test Base.invokelatest(narrow, Int32(127), Int32(1), Int32(15), Int32(1 << 26)) === UInt32(4 * (127 + 15 * Int64(1) << 26))
        g = Core.eval(MB, :((X, origin, lane, kf, xk, xr) -> $wide))
        X = zeros(Float16, 8)
        @test UInt(Base.invokelatest(g, X, 1, Int64(lane), kf, xk, xr)) - UInt(pointer(X)) == truth
    end
    @testset "Copy paths fetch their elements under both addresses" begin
        rng = MersenneTwister(77)
        X = rand(rng, Float16, 1 << 17); Y = rand(rng, Float32, 1 << 16)
        plans = (MB.reference_plan(depth=16, stagger=0), MB.reference_plan(depth=32, stagger=0),
                 MB.reference_plan(depth=32, buffers=2))
        for p in plans, op in (:A, :B), tid in (0, 37, 127), address in (MB.UniformBase{Int64}(), MB.BlockBase{Int64}())
            got, expected = plan_fetch(p, op, address, X, 9, copy_strides(p, op, 264), 128, 32, tid)
            @test got == expected
        end
        fma = MB.GemmPlan(FMA_SHARED; input_types=(Float32, Float32))
        for p in (fma, shared_bases(fma), shared_bases(MB.GemmPlan(FMA_SHARED; input_types=(Float32, Float32), copy_order=(:k, :r)))),
            op in (:A, :B), tid in (0, 255), address in (MB.UniformBase{Int64}(), MB.BlockBase{Int64}())
            got, expected = plan_fetch(p, op, address, Y, 5, copy_strides(p, op, 136), 64, 32, tid)
            @test got == expected
        end
        winner = MB.Config{MB.Coop,2,4,2,2,1,(0,1),true,4,Int32,MB.Pipeline{1,true,true}}
        plain = MB.Config{MB.Coop,4,4,2,2,2,(2,2),true,8,Int32,1}
        for cfg in (winner, plain), op in (:A, :B), tid in (0, 101),
            address in (MB.UniformBase{Int32}(), MB.BlockBase{Int32}())
            strides = MB.vecdim(cfg, Val(op)) === :r ? (1, 264) : (264, 1)
            got, expected = config_fetch(cfg, op, address, X, 9, strides, 128, 32, tid)
            @test got == expected
        end
        for op in (:A, :B), address in (MB.UniformBase{Int32}(), MB.BlockBase{Int32}())
            strides = MB.vecdim(FMA_SHARED, Val(op)) === :r ? (1, 136) : (136, 1)
            got, expected = config_fetch(FMA_SHARED, op, address, Y, 5, strides, 64, 32, 200)
            @test got == expected
        end
    end
end

# Lavapipe runs FMA plans: shared-base copies shift a device address by each
# repetition's uniform delta, which no reference recipe exercises there.
function gpu(d)
    @testset "Shared-base plan copies $(typeof(d))" begin
        cfg = FMA_SHARED
        if !MB.fitsdevice(cfg, Mantle.caps(d), Float32)
            @test_skip MB.fitsdevice(cfg, Mantle.caps(d), Float32)
            return nothing
        end
        for order in ((:r, :k), (:k, :r)), (ta, tb) in ((false, false), (true, false), (true, true))
            p = shared_bases(MB.GemmPlan(cfg; input_types=(Float32, Float32), copy_order=order))
            @test MB.validate_plan(p)
            m, n, k = 2MB.bm(cfg), 2MB.bn(cfg), 3MB.bk(cfg)
            rng = MersenneTwister(m + n + k)
            ah = rand(rng, Float32, m, k) .- 0.5f0; bh = rand(rng, Float32, k, n) .- 0.5f0
            ar = KI.allocate(d, Float32, ta ? (k, m) : (m, k)); copyto!(ar, ta ? permutedims(ah) : ah)
            br = KI.allocate(d, Float32, tb ? (n, k) : (k, n)); copyto!(br, tb ? permutedims(bh) : bh)
            c = KI.allocate(d, Float32, (m, n)); copyto!(c, zeros(Float32, m, n))
            l = MB.launch(p, c, ta ? transpose(ar) : ar, tb ? transpose(br) : br; static=false)
            # Operands contiguous along their copy vectors take 16-byte copies from one
            # uniform base (A transposed and B as is, for this atom).
            va = (ta ? :k : :r) === MB.vecdim(cfg, Val(:A)); vb = (tb ? :r : :k) === MB.vecdim(cfg, Val(:B))
            @test typeof(l.kern) === MB.PlannedGemmKernel{p,va,vb,false,MB.address_index_type(d)}
            @test l.args[8] === Val(va) && l.args[9] === Val(vb)
            (ta, tb) == (true, false) && @test va && vb
            MB.launch!(d, (l,)); KI.synchronize(d)
            @test Array(c) ≈ ah * bh rtol=1e-5
        end
    end
    nothing
end
end
