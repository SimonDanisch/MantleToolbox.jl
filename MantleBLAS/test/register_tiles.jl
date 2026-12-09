module RegisterTileTests
using Test, Random, Mantle
import KernelInterface as KI
import MantleBLAS as MB
import MantleBLAS: dot4

# A register tile's multiply updates its TM*TN accumulator elements once per K step. Until
# to-do #69 it built that tuple with `ntuple` over a closure, inside which an element's index
# is a run-time value: whether the closure was inlined, and the fragments stayed in
# registers, was the backend's inline-cost decision. CUDA.jl's device `muladd` is a foreign
# call (cost 20), which put the FMA atom's closure over Julia's threshold: every multiply
# called it 16 times with its fragments in local memory, 18464 bytes per thread and
# 0.22 TFLOPS at 1023x1025x1027 on an RTX 3070 Laptop, 6.4 on Vulkan, where Lava inlines
# every function an alloca reaches. The update is now one literal-indexed expression per
# accumulator element (`MB.mma_expr`).

tile(::Type{<:MB.RegisterTile{TM,TN}}) where {TM,TN} = (TM, TN)

"A's row and B's column of accumulator element `q`, rows fastest."
element(::Type{<:MB.RegisterTile{TM}}, q) where {TM} = ((q - 1) % TM + 1, (q - 1) ÷ TM + 1)

"""Random A and B fragments of `AT` and an accumulator, small integers: every product and
sum is exact, whether or not the compiler fuses a `muladd`."""
function fragments(::Type{AT}, rng) where {AT<:MB.FMA}
    TM, TN = tile(AT)
    x() = Float32(rand(rng, -16:16))
    v() = ntuple(_ -> VecElement(x()), 4)
    (ntuple(_ -> v(), TM), ntuple(_ -> v(), TN), ntuple(_ -> x(), TM * TN))
end
function fragments(::Type{AT}, rng) where {AT<:MB.OuterProduct}
    TM, TN = tile(AT)
    x() = Float32(rand(rng, -16:16))
    v(n) = ntuple(_ -> VecElement(x()), n)
    (v(TM), v(TN), ntuple(_ -> x(), TM * TN))
end
product(::Type{<:MB.FMA}, a, b, c) = dot4(a, b, c)
product(::Type{<:MB.OuterProduct}, a, b, c) = muladd(a.value, b.value, c)

"Whether `ex` defines an anonymous function anywhere."
hasclosure(ex) = ex isa Expr && (ex.head === :-> || any(hasclosure, ex.args))

function cpu()
    @testset "register tile updates are one expression per accumulator element" begin
        rng = MersenneTwister(69)
        for AT in (MB.FMA{4,4}, MB.FMA{2,4}, MB.OuterProduct{4,8,8,4}, MB.OuterFMA{8,4})
            TM, TN = tile(AT)
            ex = MB.mma_expr(AT)
            update = ex.args[2]
            @test ex.head === :(=) && ex.args[1] === :c_i_j
            @test update.head === :tuple && length(update.args) == TM * TN && !hasclosure(update)
            f = @eval (a_i, b_j, c_i_j) -> $update
            a, b, c = fragments(AT, rng)
            @test Base.invokelatest(f, a, b, c) ==
                  ntuple(q -> ((t, u) = element(AT, q); product(AT, a[t], b[u], c[q])), TM * TN)
        end
    end
end

const CUDAEXT = Base.get_extension(Mantle, :MantleCUDAExt)

"Whether `d`'s backend reports a compiled kernel's thread-private memory (`privatebytes`)."
supported(d) = false
if CUDAEXT !== nothing
    supported(::CUDAEXT.CUDADevice) = true
    privatebytes(k::KI.Kernel{<:CUDAEXT.CUDADevice}) = CUDAEXT.CUDA.memory(k.kern.kern.kernel).var"local"
end

function gpu(d)
    @testset "register tiles keep their fragments out of local memory" begin
        exact = (MB.Config{MB.FMA{4,4},2,2,2,2,8,(1,1),true,8,Int32,1},
                 MB.Config{MB.OuterProduct{4,8,8,4},2,2,2,2,16,(1,1),true,8,Int32,MB.Pipeline{1,false,true}})
        for c in (exact..., map(MB.guardedconfig, exact)...)
            BM, BN, BK = MB.bm(c), MB.bn(c), MB.bk(c)
            M, N, K = MB.isexact(c) ? (2BM, 2BN, 3BK) : (2BM - 3, 2BN + 1, 3BK - 1)
            A = KI.allocate(d, Float32, (M, K)); B = KI.allocate(d, Float32, (K, N)); C = KI.allocate(d, Float32, (M, N))
            l = MB.launch(c, C, A, B)
            tt = Tuple{map(a -> Core.Typeof(KI.argconvert(d, a)), l.args)...}
            k = KI.kernel_function(d, l.kern, tt; MB.compile_options(d, l.workgroup_bound, l.group)...)
            @test (c, privatebytes(k)) == (c, 0)
        end
    end
end

end
