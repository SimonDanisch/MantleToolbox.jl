# Julia generators can only call methods defined before them. The copy
# sources, including im2col and packed weights, are installed before this file.

function Mantle.staged_matrix_subgroups(::GemmKernel{P}) where {P}
    shared_matrix_operands(P) || return 1
    # Copies precede each matrix phase collectively. The phase and the
    # epilogue differ by subgroup ID only, and use that ID to address their tile.
    p = params(plan_tile(P))
    return p.WM * p.WN
end

@generated function (::GemmKernel{P,UA,UB,VC,AI,BO})(C,A,B,bias,biasdim,epi,::Val{LA},::Val{LB},::Val{VA},::Val{VB},::Val{SO},::Val{SPLIT},
        shape,α,β) where {P,UA,UB,VC,AI,BO,LA,LB,VA,VB,SO,SPLIT}
    batched = last(fieldtypes(shape)) === BatchedGemmStrides
    source = source_names(P.copy_a.source)
    batched && (source = (source..., :batch))
    body = gemm_body(P,UA,UB,VC,AI,BO,LA,LB,VA,VB,SO,eltype(A),eltype(B),SPLIT; batched)
    quote
        $(shape_bindings(shape, params(plan_tile(P)).I, source)...)
        $body
    end
end

@generated function validated_plan(::Val{P}) where P
    validate_plan(P)
    return :(true)
end
