# Run from the application's root environment (which supplies AMDGPU/CUDA), after
# loading MantleBLAS and including baselines.jl. Both callbacks must accumulate in
# Float32. Use the same input and output types on both backends.
#
# compare_vendor(d, AMDGPU.ROCArray, AMDGPU.synchronize,
#     (C,A,B) -> AMDGPU.rocBLAS.gemm_ex!('N','N',1f0,A,B,0f0,C; compute_type=Float32))
# compare_vendor(d, CUDA.CuArray, CUDA.synchronize,
#     (C,A,B) -> CUDA.CUBLAS.gemm!('N','N',1f0,A,B,0f0,C; compute_type=Float32))
using Mantle, MantleBLAS

function compare_vendor(d, allocate_vendor, synchronize_vendor, vendor_mul!;
                        shapes=SHAPES, T=Float16, Tc=Float16, ranking=nothing,
                        autotune=false, configs=nothing)
    rows = []
    for (M, N, K) in shapes
        Ah = rand(T, M, K) .- T(0.5)
        Bh = rand(T, K, N) .- T(0.5)
        av = allocate_vendor(Ah); bv = allocate_vendor(Bh)
        cv = allocate_vendor(zeros(Tc, M, N))
        vendor_mul!(cv, av, bv); synchronize_vendor()
        ref = Array(cv)
        # Check the vendor result too: a default mixed-type mul! may silently use
        # another accumulation type, or a generic kernel rather than BLAS.
        for (i, j) in ((1, 1), (M, N), (cld(M, 2), cld(N, 2)))
            expected = sum(Float64(Ah[i, k]) * Float64(Bh[k, j]) for k in 1:K)
            @assert isapprox(ref[i, j], expected;
                atol=Tc === Float16 ? 2e-3 : 1e-4,
                rtol=Tc === Float16 ? 1e-3 : 1e-4)
        end
        A = KI.allocate(d, T, (M, K)); copyto!(A, Ah)
        B = KI.allocate(d, T, (K, N)); copyto!(B, Bh)
        C = KI.allocate(d, Tc, (M, N))
        MantleBLAS.gemm!(C, A, B; ranking); KI.synchronize(d)
        error = maximum(abs.(Float32.(Array(C)) .- Float32.(ref))) / maximum(abs, Float32.(ref))
        @assert error < (Tc === Float16 ? 2e-3 : 1e-4)
        rv = slope_ms(() -> vendor_mul!(cv, av, bv), synchronize_vendor)
        r = slope_ms(() -> MantleBLAS.gemm!(C, A, B; ranking), () -> KI.synchronize(d))
        tuned = if autotune && N > 1
            result = MantleBLAS.tune(C, A, B; configs)
            MantleBLAS.gemm!(C, A, B; ranking=result.ranking); KI.synchronize(d)
            tuned_error = maximum(abs.(Float32.(Array(C)) .- Float32.(ref))) / maximum(abs, Float32.(ref))
            @assert tuned_error < (Tc === Float16 ? 2e-3 : 1e-4)
            rt = slope_ms(() -> MantleBLAS.gemm!(C, A, B; ranking=result.ranking), () -> KI.synchronize(d))
            (tflops=tflops(M, N, K, rt.med), config=string(first(result.ranking)), error=tuned_error)
        else
            nothing
        end
        row = (device=Mantle.devicename(d), input=string(T), output=string(Tc),
               accumulation="Float32", M, N, K, error,
               mantleblas_tflops=tflops(M, N, K, r.med), vendor_tflops=tflops(M, N, K, rv.med), tuned)
        push!(rows, row)
        println(row); flush(stdout)
    end
    rows
end
