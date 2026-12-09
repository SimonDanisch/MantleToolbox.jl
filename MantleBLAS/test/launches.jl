# Host-only contract of MantleBLAS's launch path: every launch is an ordinary
# KernelInterface kernel compiled with its workgroup size as the bound (`maxthreads`).
# No physical device is constructed.
module LaunchTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
import MantleBLAS as MB

# A KernelInterface backend that records instead of compiling: the options
# `kernel_function` was given and the geometry of each launch, in order.
struct ProbeDevice <: Mantle.Device
    launches::Vector{Any}
end
ProbeDevice() = ProbeDevice(Any[])
Mantle.caps(::ProbeDevice) = Mantle.DeviceCaps(false,0,32,32,49152,1024,1,32)
KI.argconvert(::ProbeDevice, x) = x
KI.kernel_function(d::ProbeDevice, f::F, tt::TT = Tuple{}; kwargs...) where {F,TT} =
    KI.Kernel(d, (; f, tt, options = (; kwargs...)))
KI.max_work_group_size(k::KI.Kernel{ProbeDevice}) = k.kern.options.maxthreads
KI.max_work_group_dims(::ProbeDevice) = (1024,1024,64)
function KI.launch(k::KI.Kernel{ProbeDevice}, groups::Dims{3}, items::Dims{3}, args::Tuple; kwargs...)
    push!(k.backend.launches, (; k.kern.f, k.kern.tt, k.kern.options, groups, items, args))
    return nothing
end

function cpu()
    plain = ProbeDevice()
    args = (1, 2f0)
    @testset "KernelInterface launches" begin
        @test MB.address_index_type(plain) === MB.address_index_type(Mantle.Device) === Int32
        # A sequence is ordinary launches in order, here a GEMM and its reduction.
        MB.launch!(plain, (MB.KernelLaunch(identity, args, 300, 128),
                           MB.KernelLaunch(MB.splitk_reduce!, args, 256, 256)))
        first_launch, second_launch = plain.launches
        @test first_launch.f === identity && second_launch.f === MB.splitk_reduce!
        @test first_launch.tt === Tuple{Int,Float32} && first_launch.args === args
        # Each kernel is bounded by its own workgroup on every device, as Tensile's and
        # CUTLASS's are.
        @test first_launch.options == (; maxthreads = 128)
        @test second_launch.options == (; maxthreads = 256)
        @test (first_launch.groups, first_launch.items) == ((3,1,1), (128,1,1))
        @test (second_launch.groups, second_launch.items) == ((1,1,1), (256,1,1))
        # An empty range launches nothing.
        MB.launch!(plain, [MB.KernelLaunch(identity, args, 0, 128)])
        @test length(plain.launches) == 2
        @test MB.KernelLaunch(identity, args, Int32(256), UInt(128)).group === 128
    end
    # A kernel generator's slots are the method's static parameters and arguments, and Julia
    # marks only the first 32 `@nospecialize`: with fourteen shape arguments the GEMM
    # kernels had 38 and 39, and every precompile printed a warning per slot past 32.
    @testset "kernel generators within 32 nospecialize slots" begin
        cfg = MB.Config{MB.FMA{2,2},2,2,2,2,4,(1,1),true,8,Int32,1}
        plan = MB.GemmPlan(cfg; input_types = (Float32, Float32))
        for kern in (MB.GemmKernel{cfg,true,true,Int64,Tuple{UInt32,UInt32,UInt32}}(), MB.PlannedGemmKernel{plan,true,true,false,Int64,Tuple{UInt32,UInt32,UInt32}}())
            m = only(methods(kern))
            sparams = 0; sig = m.sig
            while sig isa UnionAll
                sparams += 1; sig = sig.body
            end
            @test m.generator !== nothing
            @test sparams + m.nargs <= 32
        end
    end
    @testset "backend answers by device type" begin
        if isdefined(Mantle, :LavaDevice)
            @test MB.address_index_type(Mantle.LavaDevice) === Int64
        end
        # Mantle's native devices, from the types alone: no device is made.
        for (mantle, blas, name) in ((:MantleROCmExt, :MantleBLASROCmExt, :ROCmDevice),
                                     (:MantleCUDAExt, :MantleBLASCUDAExt, :CUDADevice))
            ext = Base.get_extension(Mantle, mantle)
            ext === nothing && continue
            @test Base.get_extension(MantleBLAS, blas) !== nothing
            @test MB.address_index_type(getglobal(ext, name)) === Int64
        end
    end
end
end
