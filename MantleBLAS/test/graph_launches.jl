module GraphLaunchTests

using Test, Mantle, LinearAlgebra, Random
import MantleBLAS as MB

function packed_int8_tests(dev)
    staged = MB.staged_matrix_facts(dev)
    facts = something(staged, Mantle.caps(dev))
    isempty(MB.matrix_intrinsics(facts, Float16, Float16)) && return
    @testset "Packed INT8 GEMM decodes inside the generated copy" begin
        rng = Xoshiro(492)
        cases = [(256, 256, 256, Float16, 0f0, false), (129, 45, 95, Float32, 0.5f0, false)]
        staged === nothing && push!(cases, (256, 256, 256, Float16, 0f0, true))
        for (m, n, k, T, β, scale_after) in cases
            words = rand(rng, UInt32, cld(m, 4), k)
            scales = rand(rng, Float32, m) ./ 128
            x = Float16.(rand(rng, Float32, k, n) .- 0.5f0)
            bias = rand(rng, Float32, m) .- 0.5f0
            initial = fill(T(-0.25), m, n)
            raw = [reinterpret(Int8, UInt8((words[cld(i, 4), j] >> (8 * mod(i - 1, 4))) & 0xff))
                     for i in 1:m, j in 1:k]
            product = if scale_after
                (Float32.(raw) * Float32.(x)) .* scales
            else
                Float32.(Float16.(Float32.(raw) .* scales)) * Float32.(x)
            end
            expected = abs.(T.(product .+ bias .+ β .* initial))
            q, s, b, d, out = map(a -> Mantle.Buffer(dev, a), (words, scales, x, bias, initial))
            try
                weight = MB.PackedInt8Weights(q, s, m; scale_after)
                g = Mantle.Graph(dev)
                selected = MB.derivedexecution(dev, out, weight, b; β)
                choice = MB.ExecutionChoice(selected.config, 1)
                MB.gemm_dispatch!(g, out, weight, b; name = "packed", β, bias = d, epi = abs, ranking = (choice,))
                pass = only(Mantle.passes(g))
                for resource in (q, s)
                    id = Mantle.usageid(g, resource)
                    usage = only(usage for (key, usage) in Mantle.usages(pass) if key == id)
                    @test Mantle.reads(usage) && !Mantle.writes(usage)
                end
                Mantle.runonce!(g)
                @test norm(Float32.(Array(out)) .- Float32.(expected)) < 1f-3 * norm(expected)

                c = Mantle.storage(out)
                copyto!(c, initial)
                packed = MB.PackedInt8Weights(Mantle.storage(q), Mantle.storage(s), m; scale_after)
                MB.gemm!(c, packed, Mantle.storage(b); β, bias = Mantle.storage(d), epi = abs,
                         ranking = (choice,))
                Mantle.waitidle(dev)
                @test norm(Float32.(Array(c)) .- Float32.(expected)) < 1f-3 * norm(expected)
            finally
                foreach(Mantle.free!, (q, s, b, d, out))
            end
        end
    end
end

function run(dev)
    @testset "MantleBLAS graph launches" begin
        packed_int8_tests(dev)
        @test MB.copy_walk(32, 72, 8, :r, 32, :k) === nothing
        @test MB.copy_walk(32, 96, 8, :r, 32, :k) !== nothing
        @testset "Narrow products fit register tiles" begin
            caps = Mantle.DeviceCaps(false, 0, 64, 0, 65536, 1024, 0, 0,
                NTuple{4,Int}[], Mantle.MatrixShape[], Mantle.Shaders.MatrixShapeRange[], false, false, false, Int32)
            for n in (1, 3), layouts in ((:r, :k), (:k, :r))
                op = MB.GemmOperation(128, n, 256, Float16, Float16, Float16, layouts, false)
                tile = MB.register_tile(op, caps)
                @test MB.copy_width(tile, :B, Float16, :r; order = layouts[2]) > 0
            end
        end
        @testset "GEMM and GEMV graph output access" begin
            for n in (1, 17), β in (0f0, 0.5f0)
                g = Mantle.Graph(dev)
                a = Mantle.Buffer(dev, ones(Float32, 64, 256))
                b = Mantle.Buffer(dev, ones(Float32, 256, n))
                out = Mantle.Transient.Buffer(g, Float32, (64, n))
                MB.gemm_dispatch!(g, out, a, b; name = "product", β)
                id = Mantle.usageid(g, out)
                accesses = [usage for pass in Mantle.passes(g) for (key, usage) in Mantle.usages(pass) if key == id]
                @test any(Mantle.writes, accesses)
                @test any(Mantle.reads, accesses) == !iszero(β)
            end
        end
        @testset "GEMM and GEMV with graph-owned workspace" begin
            for n in (1, 17)
                g = Mantle.Graph(dev)
                a = Mantle.Buffer(dev, ones(Float32, 64, 256))
                b = Mantle.Buffer(dev, ones(Float32, 256, n))
                out = Mantle.Buffer(dev, fill(4f0, 64, n))
                dst = Mantle.viewof(out, (64, n))
                MB.gemm_dispatch!(g, dst, a, b; name = "product", α = 0.5f0, β = 0.5f0)
                Mantle.runonce!(g)
                @test Array(Mantle.storage(out)) == fill(130f0, 64, n)
            end
        end

        @testset "implicit convolution with padding and two images" begin
            g = Mantle.Graph(dev)
            x = Mantle.Buffer(dev, ones(Float32, 8, 8, 2, 2))
            w = Mantle.Buffer(dev, ones(Float32, 3, 3, 2, 3))
            out = Mantle.Buffer(dev, zeros(Float32, 8, 8, 3, 2))
            MB.conv_dispatch!(g, Mantle.viewof(out, size(out)), x, w; name = "convolution", pad = 1)
            Mantle.runonce!(g)
            overlap = Float32[2, 3, 3, 3, 3, 3, 3, 2]
            expected = repeat(reshape(2 .* (overlap * overlap'), 8, 8, 1, 1), 1, 1, 3, 2)
            @test Array(Mantle.storage(out)) == expected
        end

        @testset "attention with a broadcast mask" begin
            g = Mantle.Graph(dev)
            q = Mantle.Buffer(dev, zeros(Float32, 16, 16, 2))
            k = Mantle.Buffer(dev, zeros(Float32, 16, 16, 2))
            v = Mantle.Buffer(dev, ones(Float32, 16, 16, 2))
            mask = Mantle.Buffer(dev, fill(-Inf32, 16, 16))
            out = Mantle.Buffer(dev, fill(4f0, 16, 16, 2))
            MB.attention_dispatch!(g, Mantle.viewof(out, size(out)), q, k, v; name = "attention", mask)
            Mantle.runonce!(g)
            @test iszero(Array(Mantle.storage(out)))
        end

        @testset "attention key partitions and merge" begin
            @test MB.attention_key_partition(8, 4096, 64, 48) == (384, 11)
            @test MB.attention_key_partition(128, 4096, 64, 48) == (4096, 1)
            width, queries, keys = 16, 23, 4103
            q = reshape(Float16.(sin.(Float32.(1:width * queries * 2))), width, queries, 1, 2)
            k = reshape(Float16.(cos.(Float32.(1:width * keys * 2))), width, keys, 1, 2)
            v = reshape(Float16.(sin.(Float32.(1:width * keys * 2) ./ 7)), width, keys, 1, 2)
            mask = repeat(reshape(range(-8f0, 0f0; length = keys), keys, 1), 1, queries)
            mask[1:(keys ÷ 2), 1] .= -Inf32
            mask[:, end] .= -Inf32
            g = Mantle.Graph(dev)
            out = Mantle.Buffer(dev, zeros(Float32, size(q)))
            args = map(x -> Mantle.Buffer(dev, x), (q, k, v, mask))
            try
                MB.attention_dispatch!(g, out, args[1:3]...; name = "attention", mask = args[4])
                if Mantle.caps(dev).cores >= 8
                    @test any(p -> p.name == "attention.2", Mantle.passes(g))
                end
                Mantle.runonce!(g)
                got = Array(Mantle.storage(out))
                for b in 1:2
                    scores = Float32.(k[:, :, 1, b])' * Float32.(q[:, 1:end-1, 1, b]) ./ sqrt(Float32(width))
                    scores .+= mask[:, 1:end-1]
                    p = exp.(scores .- maximum(scores; dims = 1))
                    expected = Float32.(v[:, :, 1, b]) * (p ./ sum(p; dims = 1))
                    @test maximum(abs, got[:, 1:end-1, 1, b] .- expected) < 2f-3
                    @test iszero(got[:, end, 1, b])
                end
                MB.attention!(Mantle.storage(out), map(Mantle.storage, args[1:3])...; mask = Mantle.storage(args[4]))
                Mantle.waitidle(dev)
                @test Array(Mantle.storage(out)) ≈ got
            finally
                foreach(Mantle.free!, args)
                Mantle.free!(out)
            end
        end

        @testset "attention shares scores across a full output head" begin
            facts = Mantle.DeviceCaps(true, 16, 32, 32, 48 * 1024, 1024, 1, 0)
            op = MB.AttentionOperation(4096, 4118, 128, 128, Float16, Float16, Float16, Float16,
                                       (:k, :k, :r), false)
            spec = MB.attention_spec(op, facts; shuffles = true)
            @test MB.bn(spec.pv) == op.Ev
            @test MB.atomof(spec.qk) <: MB.Cooperative
        end

        @testset "workgroup attention derives two compatible products" begin
            facts = Mantle.DeviceCaps(true, 16, 32, 32, 48 * 1024, 1024, 48, 0,
                                      [(128, 32, 16, 16)])
            ranges = [Mantle.Shaders.MatrixShapeRange(only(facts.shapes), 1024)]
            facts = Mantle.DeviceCaps(facts; shape_ranges = ranges)
            op = MB.AttentionOperation(4096, 4118, 72, 96, Float16, Float16, Float16, Float32,
                                       (:k, :k, :r), false)
            spec = MB.workgroup_attention_spec(op, facts, 8)
            @test (spec.rows, spec.keys, spec.depth, spec.values, spec.threads) == (128, 16, 80, 96, 128)
            @test MB.workgroup_attention_spec(op, Mantle.DeviceCaps(facts; wggran = NTuple{4,Int}[]), 8) === nothing
            small = MB.AttentionOperation(23, 4118, 72, 96, Float16, Float16, Float16, Float32,
                                          (:k, :k, :r), false)
            @test MB.workgroup_attention_spec(small, facts, 8) === nothing
        end

        if Mantle.Shaders.supports_tensor_addressing(dev) && Mantle.Shaders.supports_coopmat_reduce(dev) &&
           Mantle.Shaders.supports_coopmat_perelement(dev) && Mantle.Shaders.supports_coopmat_convert(dev) &&
           !isempty(Mantle.caps(dev).wggran)
            @testset "workgroup attention with padded heads and a partial key tile" begin
                width, values, queries, keys = 72, 56, 67, 77
                heads = max(Mantle.caps(dev).cores, 2)
                shape(e, l) = (e, l, heads, 2)
                inputs(f, e, l) = reshape(Float16.(f.(Float32.(1:prod(shape(e, l))) ./ 11)), shape(e, l))
                q, k, v = inputs(sin, width, queries), inputs(cos, width, keys), inputs(sin, values, keys)
                g = Mantle.Graph(dev)
                out = Mantle.Buffer(dev, zeros(Float16, shape(values, queries)))
                args = map(x -> Mantle.Buffer(dev, x), (q, k, v))
                try
                    launch = only(MB.attention_launches(dev, out, args..., nothing, nothing))
                    @test launch.kern isa MB.WorkgroupAttentionKernel
                    MB.attention_dispatch!(g, out, args...; name = "attention")
                    Mantle.runonce!(g)
                    got = Array(Mantle.storage(out))
                    MB.attention!(Mantle.storage(out), map(Mantle.storage, args)...; workgroup_only = true)
                    Mantle.waitidle(dev)
                    @test Array(Mantle.storage(out)) == got
                    for (h, b) in ((1, 1), (heads, 2))
                        scores = Float32.(k[:, :, h, b])' * Float32.(q[:, :, h, b]) ./ sqrt(Float32(width))
                        p = exp.(scores .- maximum(scores; dims = 1))
                        expected = Float32.(v[:, :, h, b]) * (p ./ sum(p; dims = 1))
                        @test maximum(abs, Float32.(got[:, :, h, b]) .- expected) < 2f-3
                    end
                finally
                    foreach(Mantle.free!, args)
                    Mantle.free!(out)
                end
            end
        end

        @testset "attention probabilities (head width $width)" for (width, queries, keys) in ((32, 23, 45), (128, 64, 77))
            q = reshape(Float16.(sin.(Float32.(1:width * queries))), width, queries)
            k = reshape(Float16.(cos.(Float32.(1:width * keys))), width, keys)
            v = reshape(Float16.(sin.(Float32.(1:width * keys) ./ 5)), width, keys)
            scores = Float32.(k)' * Float32.(q) ./ sqrt(Float32(width))
            p = exp.(scores .- maximum(scores; dims = 1))
            expected = Float32.(v) * (p ./ sum(p; dims = 1))
            g = Mantle.Graph(dev)
            out = Mantle.Buffer(dev, zeros(Float16, width, queries))
            operands = map(x -> Mantle.Buffer(dev, x), (q, k, v))
            try
                @test MB.attention_dispatch!(g, out, operands...; name = "attention") === out
                Mantle.runonce!(g)
                @test maximum(abs, Float32.(Array(Mantle.storage(out))) .- expected) < 2f-3
            finally
                foreach(Mantle.free!, operands)
                Mantle.free!(out)
            end
        end
    end
end

end
