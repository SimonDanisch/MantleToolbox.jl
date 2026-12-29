using Test, IdeogramRunner, ColorTypes
using LazyArtifacts: artifact_meta
import KernelInterface as KI
import Mantle

const IR = IdeogramRunner

@testset "Checkpoint artifacts and prompt formatting" begin
    toml = joinpath(pkgdir(IR), "Artifacts.toml")
    names = Set{String}()
    for file in readdir(dirname(pathof(IR)); join=true)
        endswith(file, ".jl") || continue
        for binding in eachmatch(r"artifact\"([^\"]+)\"", read(file, String))
            push!(names, binding.captures[1])
        end
    end
    @test length(names) == 9
    for name in sort!(collect(names))
        meta = artifact_meta(name, toml)
        @test meta !== nothing
        @test meta["lazy"]
        download = only(meta["download"])
        @test endswith(download["url"], "/assets-v1/$name.tar.gz")
        @test occursin(r"^[0-9a-f]{64}$", download["sha256"])
    end

    # This fetches the tokenizer and VAE artifact, about 131 MiB.
    tokenizer = IR.load_tokenizer(nothing)
    prompt = "A ceramic fox on a blue pedestal"
    # Token IDs from the upstream tokenizer.json, including the chat template.
    edit_ids = [151644, 872, 198, 32, 42024, 38835, 389, 264, 6303, 91655, 151645, 198]
    @test IR.checked_prompt_ids((; tokenizer), prompt, true) == edit_ids
    @test IR.checked_prompt_ids((; tokenizer), prompt, false) == [edit_ids; 151644; 77091; 198]
    @test_throws ArgumentError IR.checked_prompt_ids((; tokenizer), "  ", false)
    @test_throws ArgumentError IR.checked_prompt_ids((; tokenizer), repeat(" fox", 300), true)
end

function decode_packed_weights!(out, words, scales, codebook, decode, k, n)
    i = Int32(KI.get_global_id().x) - Int32(1)
    i < n || return nothing
    row, run = divrem(i, k ÷ Int32(16))
    block, lane_run = divrem(run, Int32(4))
    key = block * Int32(64) + lane_run * Int32(8)
    fragments = decode((words, scales, codebook), row, key, k)
    base = row * k + key
    @inbounds for (fragment, offset) in zip(fragments, Int32.((0, 4, 32, 36)))
        for lane in Int32(1):Int32(4)
            out[base + offset + lane] = fragment[lane].value
        end
    end
    return nothing
end

@testset "Packed NF4 decoding and projection on the device" begin
    dev = Mantle.Device()
    rows, k = 77, 192
    codes = UInt8[mod(3key + 5row + key ÷ 8, 16) for key in 0:k-1, row in 0:rows-1]
    packed_bytes = vec((codes[1:2:end, :] .<< 4) .| codes[2:2:end, :])
    scales = Float32[2f0 ^ (mod(3row + block, 7) - 3) for row in 0:rows-1 for block in 0:k÷64-1]
    codebook = Float32.(range(-1, 1; length=16))
    key = "test.weight"
    raw = Dict{String,Any}(
        key => packed_bytes, key * ".absmax" => scales, key * ".quant_map" => codebook,
        key * ".quant_state.bitsandbytes__nf4" => collect(codeunits(
            IR.JSON3.write((; shape=(rows, k), quant_type="nf4", blocksize=64)))),
    )
    weights = IR.Weights(dev, raw)
    packed = IR.weight(weights, key; matrix=true)
    @test size(packed) == (rows, k)
    @test IR.weight(weights, key; matrix=true) === packed

    out = Mantle.Buffer(dev, Float16, (k, rows))
    columns = 21
    input = Float16[(mod((2i + 3j) * (i + j), 19) - 9) / 16 for i in 1:k, j in 1:columns]
    activation = Mantle.Buffer(dev, input)
    product = Mantle.Buffer(dev, Float32, (rows, columns))
    try
        graph = Mantle.Graph(dev)
        n = rows * k ÷ 16
        Mantle.dispatch!(graph, decode_packed_weights!,
                         (out, packed.arrays..., packed.decode, Int32(k), Int32(n)), n;
                         group=32, name="decode-nf4")
        Mantle.runonce!(graph)
        Mantle.waitidle(dev)
        expected = Float16[codebook[Int(codes[col, row]) + 1] *
                           scales[(row - 1) * (k ÷ 64) + (col - 1) ÷ 64 + 1]
                           for col in 1:k, row in 1:rows]
        @test Array(Mantle.storage(out)) == expected

        graph = Mantle.Graph(dev)
        IR.BLAS.gemm_dispatch!(graph, product, packed, activation; name="nf4-projection")
        Mantle.runonce!(graph)
        Mantle.waitidle(dev)
        reference = transpose(Float32.(expected)) * Float32.(input)
        @test Array(Mantle.storage(product)) ≈ reference rtol=1e-5
    finally
        foreach(Mantle.free!, (out, activation, product, packed.arrays...))
    end
end

@testset "Two rectangular references pack into distinct token ranges" begin
    dev = Mantle.Device()
    dims = ((8, 9), (9, 8))
    tokens = sum(h * w for (h, w) in dims)
    @test IR.reference_grid(fill(RGB{Float16}(0.25, 0.5, 0.75), 256, 288)) == first(dims)
    @test_throws ArgumentError IR.reference_grid(zeros(255, 288))
    out = Mantle.Buffer(dev, Float16, (512, tokens))
    scale = Mantle.Buffer(dev, fill(2f0, 128))
    shift = Mantle.Buffer(dev, Float32.(0:127))
    offsets = (Mantle.Buffer(dev, Int32[0]), Mantle.Buffer(dev, Int32[72]))
    moments = map(eachindex(dims), dims) do index, (h, w)
        Float16[x + 2y + 3c + 100index for x in 1:4w, y in 1:4h, c in 1:32]
    end
    refs = map(x -> Mantle.Buffer(dev, x), moments)
    try
        graph = Mantle.Graph(dev)
        for ((h, w), ref, offset) in zip(dims, refs, offsets)
            Mantle.dispatch!(graph, IR.pack_reference!,
                             (out, ref, scale, shift, offset, Int32(w), Int32(h)),
                             512 * h * w; group=256, name="pack-reference")
        end
        Mantle.runonce!(graph)
        Mantle.waitidle(dev)
        expected = map(dims, moments) do (h, w), reference
            packed = Array{Float16}(undef, 512, h * w)
            for row in 0:h-1, col in 0:w-1, y in 0:3, x in 0:3, c in 1:32
                feature = (4y + x) * 32 + c
                stat = (2 * mod(y, 2) + mod(x, 2)) * 32 + c - 1
                packed[feature, row * w + col + 1] =
                    (reference[4col + x + 1, 4row + y + 1, c] - stat) / 2
            end
            packed
        end
        @test Array(Mantle.storage(out)) == hcat(expected...)
    finally
        foreach(Mantle.free!, (out, scale, shift, offsets..., refs...))
    end
end

# The uniform API, called as DemoApp calls it, against the answers that
# tools/make_goldens.jl stored on an RTX 4000 Ada.
using DNNKernels: RunnerAPI, readsafetensors
using Random
include("goldencases.jl")
@testset "golden answers" begin
    stored = readsafetensors(joinpath(@__DIR__, "golden.safetensors"))
    got = RunnerAPI.answers(IdeogramRunner, goldencases, stored)
    score(case, kind = "answer") = RunnerAPI.similarity(IdeogramRunner.outputs(), got[case], stored["$(kind)_$case"])
    @info "IdeogramRunner golden scores" Dict(case => score(case) for case in keys(got))
    # Scores: PSNR in dB.
    @test score("fox") > 30
    @test score("beach") > 30
end
