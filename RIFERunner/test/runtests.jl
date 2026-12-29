"""
Until the port runs, this asserts the two things that are true now and must stay
true: the package loads on a machine with no assets, and the asset lookup names
a real place rather than throwing something unreadable.

The latency test that matters — `compile_stats().misses == 0` in a fresh process
— belongs here once the workload drives the real call. See SAM2Runner/test for
the shape it should take; it has to run in a subprocess because Julia's
compile-time counter is per-process.
"""

using Test, RIFERunner, ColorTypes
using RIFERunner: RIFE, interpolate!, release!, rife
using RIFERunner.DNNKernels: readsafetensors

@testset "RIFERunner" begin
    # No `assetdir()`. It is internal — it names where the artifact happens
    # to put things, so a test that calls it has to know the layout and a
    # re-export that moves a file breaks a test that never knew it depended
    # on that. Ask for the graph and the weights instead.
    @test RIFERunner.ready()
    @test RIFERunner.rifegraph() !== nothing
    @test !isempty(RIFERunner.rifeweights())
end

# torch (1, C, H, W) is Julia (W, H, C, 1); frames are (W, H) of RGB.
rgbimage(a, c) = [RGB{Float32}(a[x, y, c, 1], a[x, y, c + 1, 1], a[x, y, c + 2, 1]) for x in axes(a, 1), y in axes(a, 2)]
errors(a, b) = [abs(f(x) - f(y)) for (x, y) in zip(a, b) for f in (red, green, blue)]

# `export_rife.py`'s reference: fp32 PyTorch on the shipped weights, the midpoint
# of two striped frames moved (7, 3) pixels apart, at the graph's padded size.
@testset "RIFE against PyTorch" begin
    ref = readsafetensors(joinpath(RIFERunner.refsdir(), "reference.safetensors"))
    a, b = rgbimage(ref["imgs"], 1), rgbimage(ref["imgs"], 4)
    model = rife()
    try
        @test size(a) == RIFERunner.framesize(model)
        out = similar(a)
        interpolate!(out, model, a, b; t = only(ref["timestep"]))
        # The shipped graph runs in fp16; the reference is fp32 and unclamped. A
        # sub-pixel difference in the flow shows on the stripes' hard edges, so a
        # handful of samples differ by a few percent: 24 of 6.6M above 0.02 and
        # 71.5 dB overall, measured on a 7900 XTX. A wrong warp costs tens of dB.
        e = errors(out, rgbimage(clamp.(ref["out"], 0.0f0, 1.0f0), 1))
        @test 10 * log10(length(e) / sum(abs2, e)) > 60
        @test count(>(0.02), e) <= length(e) ÷ 10_000
    finally
        release!(model)
    end
end

# ---------------------------------------------------------------- latency
#
# The test the scaffold's docstring promised, in a **subprocess**: Julia's
# compile-time counter is per-process, and "the workload covers the editor's
# path" is only a claim about a *fresh* one.
#
# It asserts `no_pipeline_compilation` — which empties `PIPELINE_CACHE` first, so
# a Julia-side hit cannot mask a cold `VkPipelineCache` — rather than
# `compile_stats().misses`, which counts SPIR-V compiles only and says nothing
# about the driver building pipelines from that SPIR-V.
#
# And it asserts a **negative control** in the same process, because a green from
# an instrument that cannot fire is worth nothing: this repo has hit that class
# three times. The control's kernel body is novel per RUN, so neither Lava's
# cache nor the driver's cross-process one can serve it. If it does not refuse,
# the zero above means nothing and the test fails on that instead.
const LATENCY_SUBPROCESS = raw"""
using RIFERunner, KernelAbstractions, Lava, ColorTypes
using RIFERunner: framesize, interpolate!, rife
import Mantle
const KA = KernelAbstractions

# What "compiled nothing" means here: a driver that can be forbidden to compile (Vulkan's
# pipeline cache), or the kernel compile count of a device that has no such switch.
forbidden(f, ::Mantle.Device) = f()
forbidden(f, dev::Mantle.LavaDevice) =
    "--software-gpu" in ARGS ? f() : Mantle.no_pipeline_compilation(f; ctx = dev)
refusals(dev::Mantle.Device) = Mantle.kernelcompiles(dev).misses
refusals(dev::Mantle.LavaDevice) = dev.diag.pipeline_compiles_refused

backend = Mantle.Device()
model = rife(; backend)
w, h = framesize(model)
a = KA.allocate(backend, RGB{Float32}, w, max(h - 72, 1))
b = similar(a); out = similar(a)
fill!(a, RGB{Float32}(0.3f0, 0.5f0, 0.7f0))
fill!(b, RGB{Float32}(0.4f0, 0.5f0, 0.6f0))
KA.synchronize(backend)

Mantle.resetkernelcompiles!(backend)
Base.cumulative_compile_timing(true)   # off by default, and then the count stays 0
c0 = Base.cumulative_compile_time_ns()
wall = @elapsed forbidden(backend) do
    interpolate!(out, model, a, b)
    KA.synchronize(backend)
end
c1 = Base.cumulative_compile_time_ns()
refused = refusals(backend)

@kernel function _novel!(o, ::Val{K}) where {K}
    i = @index(Global)
    o[i] = o[i] * Float32(K) + Float32(K)
end
probe = KA.allocate(backend, Float32, 1024)
fill!(probe, 1.0f0); KA.synchronize(backend)
# Never compiled by any run before: Mantle keeps every pipeline in a cache on disk, and
# `time_ns() % 1_000_000` named only 10,000 kernels on Windows, where `time_ns()` steps
# by 100 ns. (`time_ns()` rather than `Random`: the test environment has no Random.)
novel = time_ns()
forbidden(backend) do
    _novel!(backend)(probe, Val(novel); ndrange = 1024)
    KA.synchronize(backend)
end
control = refusals(backend)

println("RESULT ", (; refused, control, novel, compile = (c1[1] - c0[1]) / 1e9, wall,
                      finite = all(c -> isfinite(red(c)) && isfinite(green(c)), Array(out))))
"""

@testset "RIFERunner: a fresh process compiles no pipelines" begin
    @test RIFERunner.ready()
    let
        script = tempname() * ".jl"
        write(script, LATENCY_SUBPROCESS)
        # `ignorestatus` so a crashed subprocess still hands back its output:
        # otherwise `read` throws, the output is lost, and a crash is
        # indistinguishable from "no GPU here" — which would let this testset
        # pass with zero assertions, the exact failure it exists to catch.
        # stderr to a file and read it back: `read(cmd, String)` captures stdout
        # only, so a subprocess that dies with a stacktrace hands back "" and the
        # diagnosis is lost exactly when it is needed.
        errfile = tempname()
        stdout_ = read(pipeline(ignorestatus(
            `$(Base.julia_cmd()) --project=$(Base.active_project()) $script $ARGS`),
            stderr = errfile), String)
        out = stdout_ * (isfile(errfile) ? read(errfile, String) : "")
        lines = split(out, '\n')
        i = findfirst(l -> startswith(l, "RESULT "), lines)
        if i === nothing
            @error "latency subprocess produced no RESULT" out
            @test false
        else
            r = eval(Meta.parse(lines[i][8:end]))
            @info "RIFE, first call in a fresh process" r
            @test r.finite                 # the result is still real
            if !("--software-gpu" in ARGS)
                @test r.control > 0            # …and the instrument can fire at all
                @test r.refused == 0           # every pipeline was already cached
                @test r.compile < 5.0          # the package image is being used
            end
        end
    end
end
