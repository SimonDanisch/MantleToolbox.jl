module TuningCacheTests
using Test, Mantle, MantleBLAS
import KernelInterface as KI
const MB = MantleBLAS
using ..TestSupport

mutable struct ProbeDevice <: Mantle.Device
    caps::Mantle.DeviceCaps
end
Mantle.caps(d::ProbeDevice) = d.caps
struct ProbeMatrix{T} <: AbstractMatrix{T}
    dims::Tuple{Int,Int}
    offset::Int
    strides::Tuple{Int,Int}
    alignment::Int
end
Base.size(a::ProbeMatrix) = a.dims
Mantle.gemmstrides(a::ProbeMatrix) = (a,a.offset,a.strides...)
Mantle.basealignment(a::ProbeMatrix) = a.alignment

relu(x) = max(x, zero(x))
Mantle.activationkind(::typeof(relu)) = :relu

function cpu()
    d = ProbeDevice(Mantle.DeviceCaps(false,0,32,32,49152,1024,8,32))
    other = ProbeDevice(d.caps)
    a = ProbeMatrix{Float32}((128,128),1,(1,128),16)
    plan = testplan(testtile(MB.register_atom(32),2,2,2,2,16; facts=d.caps), d.caps)
    winner = ExecutionChoice(plan,2)
    @testset "tuned choices keyed by facts and operation" begin
        clear_tuning!()
        fallback = MB.selectexecution(d,a,a,a,128,128,128)
        @test fallback != winner
        @test MB.measuredchoice(d,a,a,a) === nothing
        MB.installchoice!(d,a,a,a,winner)
        # The installed entry is the choice with its host proof: equal to the plain choice.
        installed = MB.selectexecution(d,a,a,a,128,128,128)
        @test installed == winner && installed.prepared isa MB.PreparedPlan
        # tune's reference stays the untuned choice while another one is installed.
        @test MB.derivedexecution(d,a,a,a) == fallback
        # Another device with the same facts takes the same choice, as rocBLAS takes the
        # solutions of its architecture's table.
        @test d !== other && MB.measuredchoice(other,a,a,a) == winner
        @test MB.selectexecution(d,a,a,a,128,128,128;ranking=(fallback,)) == fallback
        for kwargs in ((;α=2f0),(;β=1f0),(;bias=zeros(Float32,128)),(;epi=abs))
            @test MB.selectexecution(d,a,a,a,128,128,128;kwargs...) != winner
        end
        # Another operation (an input layout, the output's edge class) has no choice; the same
        # operation on other operands is proved again for them.
        @test MB.measuredchoice(d,a,ProbeMatrix{Float32}((128,128),1,(128,1),16),a) === nothing
        @test MB.measuredchoice(d,ProbeMatrix{Float32}((128,128),2,(1,128),16),a,a) === nothing
        @test MB.measuredchoice(d,a,ProbeMatrix{Float32}((128,128),2,(1,256),4),a) == winner
        # Other facts have no choice.
        d.caps = Mantle.DeviceCaps(d.caps;cores=16)
        @test MB.measuredchoice(d,a,a,a) === nothing
        d.caps = other.caps
        @test MB.measuredchoice(d,a,a,a) == winner
        # Invalid choices cannot replace the entry.
        ring = testplan(MB.plan_tile(plan), d.caps; stages=(1,0))
        @test MB.plan_buffers(ring) == 2
        @test_throws ArgumentError MB.installchoice!(d,a,a,a,ExecutionChoice(ring,2))
        @test MB.measuredchoice(d,a,a,a) == winner
        # Clearing a device clears its facts' choices.
        clear_tuning!(other)
        @test MB.measuredchoice(d,a,a,a) === nothing
        @test MB.selectexecution(d,a,a,a,128,128,128) == fallback
        MB.installchoice!(d,a,a,a,winner)
        clear_tuning!()
        @test isempty(MB.TUNED.entries)
    end
    @testset "bias and activation choices are separate" begin
        bias = zeros(Float32, 128)
        MB.installchoice!(d, a, a, a, winner; bias, epi=relu)
        try
            @test MB.selectexecution(d, a, a, a, 128, 128, 128; bias, epi=relu) == winner
            @test MB.measuredchoice(d, a, a, a) === nothing
            @test MB.measuredchoice(d, a, a, a; bias) === nothing
            @test MB.measuredchoice(d, a, a, a; epi=relu) === nothing
            @test MB.measuredchoice(d, a, a, a; bias=Float16.(bias), epi=relu) === nothing
            @test MB.selectexecution(d, a, a, a, 128, 128, 128; bias, epi=relu, β=1f0) != winner
            mktempdir() do dir
                path = joinpath(dir, "solutions.toml")
                MB.save_tuning(path)
                clear_tuning!()
                @test MB.load_tuning!(path) == 1
                @test MB.measuredchoice(other, a, a, a; bias, epi=relu) == winner
                @test MB.measuredchoice(other, a, a, a) === nothing
            end
        finally
            clear_tuning!()
        end
    end
    @testset "stored tables of tuned choices" begin
        clear_tuning!()
        MB.installchoice!(d,a,a,a,winner)
        path = tempname() * ".toml"
        MB.save_tuning(path)
        clear_tuning!()
        @test MB.load_tuning!(path) == 1
        @test MB.measuredchoice(d,a,a,a) == winner
        # The table is text: the facts, the operation, the plan's specification.
        row = only(MB.TOML.parsefile(path)["choice"])
        @test row["facts"] == MB.factskey(d.caps) && (row["M"], row["N"], row["K"], row["splits"]) == (128, 128, 128, 2)
        rm(path)
        # The package's table loads, every entry a valid plan for its operation.
        clear_tuning!()
        @test MB.load_tuning!() == length(MB.TUNED.entries)
        for ((facts, op), tuned) in MB.TUNED.entries
            @test MB.validated_plan(Val(MB.build(tuned.spec, op)))
        end
        clear_tuning!()
    end
    @testset "batched schedule round trip" begin
        op = MB.GemmOperation(a, a, a)
        spec = MB.plan_spec(plan, op)
        batch = MB.BatchedGemmOperation(op, 8)
        key = (MB.factskey(d), batch, Nothing, :identity)
        MB.TUNED.entries[key] = MB.TunedChoice(spec, 1, true)
        mktemp() do path, io
            close(io)
            MB.save_tuning(path)
            clear_tuning!()
            @test MB.load_tuning!(path) == 1
            @test MB.storedchoice(other, batch, nothing, identity).static
            @test MB.storedchoice(other, MB.BatchedGemmOperation(op, 2), nothing, identity) === nothing
            @test MB.measuredchoice(other, a, a, a) === nothing
        end
        clear_tuning!()
    end
end

function gpu(d)
    caps = Mantle.caps(d)
    cooperative = Mantle.supports(caps,Mantle.MatrixShape(Float16,Float32,16,16,16,Mantle.SubgroupScope()))
    T = cooperative ? Float16 : Float32
    ah,bh = rand(T,128,128).-T(.5),rand(T,128,128).-T(.5)
    A=KI.allocate(d,T,size(ah));copyto!(A,ah)
    B=KI.allocate(d,T,size(bh));copyto!(B,bh)
    C=KI.allocate(d,Float32,(128,128));fill!(C,7f0)
    choices, prior = MB.tuningpool(d, C, A, B, 128, 128, 128)
    split = findfirst(choice -> choice.splits > 1, choices)
    exact = split === nothing ? last(choices) : choices[split]
    @testset "explicit tune installation and public reuse" begin
        clear_tuning!(d)
        result=tune(C,A,B;configs=(exact,),rounds=1,target_seconds=.001,cache=true,verbose=false)
        @test only(result.ranking) == exact
        @test all(==(7f0),Array(C)) && Array(A)==ah && Array(B)==bh
        @test MB.selectexecution(d,C,A,B,128,128,128) == exact
        @test MB.selectexecution(d,C,A,B,128,128,128;ranking=(prior,)) == prior
        gemm!(C,A,B);KI.synchronize(d)
        @test Array(C) ≈ Float32.(ah)*Float32.(bh) rtol=2e-5
        @test Array(A)==ah && Array(B)==bh
        clear_tuning!(d)
        @test MB.selectexecution(d,C,A,B,128,128,128) == prior
        tune(C,A,B;configs=(exact,),rounds=1,target_seconds=.001,verbose=false)
        @test MB.measuredchoice(d,C,A,B) === nothing
    end
    @testset "tuned graph GEMM with bias and activation" begin
        bh_bias = collect(range(-2f0, 2f0; length=128))
        resource = Mantle.Buffer(d, bh_bias)
        bias = Mantle.storage(resource)
        fill!(C, 7f0)
        try
            result = tune(C, A, B; bias, epi=relu, configs=(exact,), rounds=1,
                          target_seconds=.001, cache=true, verbose=false)
            @test only(result.ranking) == exact
            @test all(==(7f0), Array(C))
            @test MB.measuredchoice(d,C,A,B; bias, epi=relu) == exact
            @test MB.measuredchoice(d,C,A,B) === nothing
            g = Mantle.Graph(d)
            MB.gemm_dispatch!(g,C,A,B; name="tuned", bias, epi=relu)
            @test length(Mantle.passes(g)) == (exact.splits == 1 ? 1 : 2)
            Mantle.runonce!(g)
            @test Array(C) ≈ relu.(Float32.(ah)*Float32.(bh) .+ bh_bias) rtol=2e-5
        finally
            clear_tuning!(d)
            Mantle.free!(resource)
        end
    end
end
end
