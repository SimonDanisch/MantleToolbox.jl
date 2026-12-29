# Packed products are DNN operations, not properties of one model runner.
# These overloads are available without loading BonsaiRunner, and retain the
# existing capability-selected PTQ1 arithmetic when the IR is lowered.

"""Declare a packed projection, including the column tail after a native product."""
function ptq1_product!(g::M.Graph, out, A::PTQ1Matrix, x; allow_matrix::Bool, name)
    m, k = size(A)
    n = length(x) ÷ k
    cooperative = allow_matrix && eltype(x) === Float16 && coopmatkernels(caps(g.dev)) &&
                  n % PTQ1_COOP_BN == 0 && m % PTQ1_COOP_BM == 0 && k % PTQ1_COOP_BK == 0
    if cooperative
        blocks = (m ÷ PTQ1_COOP_BM) * (n ÷ PTQ1_COOP_BN)
        M.dispatch!(g, ptq1_coopmat_kernel!, (out, A.data, x, Val(m), Val(n), Val(k)),
                    blocks * PTQ1_COOP_WG; group = PTQ1_COOP_WG, name)
    elseif n == 1 && eltype(x) === Float32
        ptq1_rows!(g, out, A, x; name)
    else
        # A native GEMM amortizes the weight expansion at 64 or more columns.
        covered = n < 64 ? 0 : ptq1_native_gemm!(g, out, A, x, n; name)
        if n >= 64 && covered == 0
            mt = cld(m, PTQ1_MM_BM)
            nt = cld(n, PTQ1_MM_BN)
            M.dispatch!(g, ptq1_mul_mm_kernel!,
                        (out, A.data, x, Int32(m), Int32(k), Int32(n), Int32(mt)),
                        mt * nt * PTQ1_WG; group = PTQ1_WG, name)
        elseif covered < n
            ptq1_cols!(g, out, A, x, covered, n; name)
        end
    end
    return out
end
function ptq1_product!(g::SemanticGraph, out, A::PTQ1Matrix, x; allow_matrix::Bool, name)
    semanticop!(g, "dnn.ptq1_product", (out, A.data, x);
                attrs = Dict{String,Any}("m" => A.m, "k" => A.k,
                                         "allow_matrix" => allow_matrix, "label" => String(name)))
    return out
end
function emitop!(ctx::EmitCtx, op::Op, ::Val{Symbol("dnn.ptq1_product")})
    a = op.attrs
    out, data, x = semanticargument(ctx, op, a["arguments"])
    return ptq1_product!(ctx.g, out, PTQ1Matrix(data, a["m"], a["k"]), x;
                         allow_matrix = a["allow_matrix"], name = a["label"])
end

function ptq1_rows!(g::SemanticGraph,out,A::PTQ1Matrix,x;name::AbstractString)
    eltype(x)===Float32 || throw(ArgumentError("PTQ1 decode rows require Float32 activations"))
    semanticop!(g,"dnn.ptq1_rows",(out,A.data,x);
        attrs=Dict{String,Any}("m"=>A.m,"k"=>A.k,"label"=>String(name)))
    nothing
end
function ptq1_rows2!(g::SemanticGraph,out1,A1::PTQ1Matrix,out2,A2::PTQ1Matrix,x;name::AbstractString)
    eltype(x)===Float32 || throw(ArgumentError("PTQ1 decode rows require Float32 activations"))
    A1.k==A2.k || throw(DimensionMismatch("Packed pair widths differ"))
    semanticop!(g,"dnn.ptq1_rows_pair",(out1,A1.data,out2,A2.data,x);writes=(1,3),
        attrs=Dict{String,Any}("m1"=>A1.m,"m2"=>A2.m,"k"=>A1.k,"label"=>String(name)))
    nothing
end
function ptq1_cols!(g::SemanticGraph,out,A::PTQ1Matrix,x,first::Integer,N::Integer;name::AbstractString)
    semanticop!(g,"dnn.ptq1_columns",(out,A.data,x);
        attrs=Dict{String,Any}("m"=>A.m,"k"=>A.k,"first"=>Int(first),"n"=>Int(N),"label"=>String(name)))
    nothing
end
function ptq1_native_gemm!(g::SemanticGraph,out,A::PTQ1Matrix,x,N::Integer;name::AbstractString)
    cover=32*(Int(N)÷32)
    eltype(x)===Float16 && cover>0 || return 0
    M.native_gemm_available(g.dev,Float16,Float16,eltype(out)) || return 0
    semanticop!(g,"dnn.ptq1_native_product",(out,A.data,x);
        attrs=Dict{String,Any}("m"=>A.m,"k"=>A.k,"n"=>Int(N),"cover"=>cover,"label"=>String(name)))
    cover
end
for kind in ("rows","rows_pair","columns","native_product")
    tag=Symbol("dnn.ptq1_$kind")
    @eval function emitop!(ctx::EmitCtx,op::Op,::Val{$(QuoteNode(tag))})
        emit_semantic_ptq!(ctx,op,Val($(QuoteNode(Symbol(kind)))))
    end
end
function emit_semantic_ptq!(ctx,op,::Val{:rows})
    out,data,x=semanticargument(ctx,op,op.attrs["arguments"]);a=op.attrs
    ptq1_rows!(ctx.g,out,PTQ1Matrix(data,a["m"],a["k"]),x;name=a["label"])
end
function emit_semantic_ptq!(ctx,op,::Val{:rows_pair})
    out1,data1,out2,data2,x=semanticargument(ctx,op,op.attrs["arguments"]);a=op.attrs
    ptq1_rows2!(ctx.g,out1,PTQ1Matrix(data1,a["m1"],a["k"]),
        out2,PTQ1Matrix(data2,a["m2"],a["k"]),x;name=a["label"])
end
function emit_semantic_ptq!(ctx,op,::Val{:columns})
    out,data,x=semanticargument(ctx,op,op.attrs["arguments"]);a=op.attrs
    ptq1_cols!(ctx.g,out,PTQ1Matrix(data,a["m"],a["k"]),x,a["first"],a["n"];name=a["label"])
end
function emit_semantic_ptq!(ctx,op,::Val{:native_product})
    out,data,x=semanticargument(ctx,op,op.attrs["arguments"]);a=op.attrs
    cover=ptq1_native_gemm!(ctx.g,out,PTQ1Matrix(data,a["m"],a["k"]),x,a["n"];name=a["label"])
    cover==a["cover"] || error("Packed native product capability changed during lowering")
end
