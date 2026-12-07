# Reference composition in LOGICAL matrix coordinates. No lane or fragment
# component index is inspected here; KI's backend owns physical representation.
struct ReferenceAMap{L,I}
    layout::L
    wave_m::I
    fragment::I
    phase::I
    base::I
end
@inline function (m::ReferenceAMap)(row,column)
    I=typeof(m.base)
    # Physical matrix B is logical A transpose.
    r=I(64)*m.wave_m+I(4)*I(column)+m.fragment
    k=I(16)*m.phase+I(row)
    m.base+m.layout((r,k))
end
struct ReferenceBMap{L,I}
    layout::L
    wave_n::I
    fragment::I
    phase::I
    base::I
end
@inline function (m::ReferenceBMap)(row,column)
    I=typeof(m.base)
    # Physical matrix A is logical B transpose.
    n=I(32)*m.wave_n+I(2)*I(row)+rem(m.fragment,I(2))+I(64)*div(m.fragment,I(2))
    k=I(16)*m.phase+I(column)
    m.base+m.layout((n,k))
end
struct ReferenceCMap{I}
    tile_m::I
    tile_n::I
    wave_m::I
    wave_n::I
    fragment_m::I
    fragment_n::I
    offset::I
    row_stride::I
    column_stride::I
end
@inline function matrix_coordinates(m::ReferenceCMap,row,column)
    I=typeof(m.offset)
    r=m.tile_m+I(64)*m.wave_m+I(4)*I(column)+m.fragment_m
    c=m.tile_n+I(32)*m.wave_n+I(2)*I(row)+rem(m.fragment_n,I(2))+I(64)*div(m.fragment_n,I(2))
    r,c
end
@inline function (m::ReferenceCMap)(row,column)
    r,c=matrix_coordinates(m,row,column)
    m.offset+r*m.row_stride+c*m.column_stride
end
struct ReferenceBiasMap{M}
    output::M
end
@inline (m::ReferenceBiasMap)(r,c)=first(matrix_coordinates(m.output,r,c))
struct ReferenceBounds{Map,I}
    output::Map
    rows::I
    columns::I
end
@inline function (m::ReferenceBounds)(r,c)
    row,column=matrix_coordinates(m.output,r,c)
    row<m.rows && column<m.columns
end

# A generic logical matrix slice of a static coordinate layout. The first two
# modes are physical matrix row/column; remaining modes are uniform captured
# tile/fragment coordinates. This says nothing about native lane ownership.
struct MatrixMemoryMap{L,C,I}
    layout::L
    coordinates::C
    base::I
end
@inline function (m::MatrixMemoryMap)(row,column)
    I=typeof(m.base)
    m.base+m.layout((I(row),I(column),m.coordinates...))
end

# Recipe-to-layout composition runs during kernel generation. Shared memory's
# own layout is composed with logical A/B coordinates, then generic bounded
# simplification preserves affine fragment offsets across blocked padding.
function reference_operand_layout(memory,op)
    shape=layout_shape(memory)
    length(shape)==2 || throw(UnsupportedPlan("reference operand memory must have a 128×K logical domain"))
    rows,depth=map(_layout_size,shape)
    rows==128 && depth%16==0 ||
        throw(UnsupportedPlan("reference operand memory must have a 128×K logical domain"))
    domain=((2,8),16,2,(2,2),depth÷16)
    if op===:A
        row=Layout(domain,((0,0),4,64,(1,2),0))
        k=Layout(domain,((1,2),0,0,(0,0),16))
    elseif op===:B
        row=Layout(domain,((2,4),0,32,(1,64),0))
        k=Layout(domain,((0,0),1,0,(0,0),16))
    else
        throw(ArgumentError("operand must be :A or :B"))
    end
    compose_coordinate_layout(memory,(row,k))
end

mapped_matrix(plan)=matrix_params(plan.matrix).orientation===:transpose_product
plan_scratch_bytes(plan)=mapped_matrix(plan) ? 0 : scratch_bytes(plan_config(plan))
function mapped_multiply_body(plan)
    cfg=plan_config(plan); p=params(cfg); I=p.I
    ma=QuoteNode(reference_operand_layout(plan.copy_a.destination,:A)); mb=QuoteNode(reference_operand_layout(plan.copy_b.destination,:B))
    b=quote
        map_b=MatrixMemoryMap($mb,(s÷$I(2),$I(j-1),$I(kt-1)),oB*$I($(sharedwidth(cfg))))
        physical_a_j=Shaders.coopmat_load_mapped(AcceleratedMatrix{Float16,16,16,MatrixA},
            Mantle.retype_pointer(Float16,pointer(sB)),map_b)
    end
    a=quote
        map_a=MatrixMemoryMap($ma,(s%$I(2),$I(i-1),$I(kt-1)),oA*$I($(sharedwidth(cfg))))
        physical_b_i=Shaders.coopmat_load_mapped(AcceleratedMatrix{Float16,16,16,MatrixB},
            Mantle.retype_pointer(Float16,pointer(sA)),map_a)
    end
    MultiplyBody(a,b,:(c_i_j=muladd(physical_a_j,physical_b_i,c_i_j)),:A)
end

function mapped_epilogue_value_body(plan,AI)
    mask=params(plan_config(plan)).EXACT ? :(Shaders.unmasked_matrix_element) : :(ReferenceBounds(output_map,$AI(M),$AI(N)))
    quote
        output_map=ReferenceCMap($AI(tm),$AI(tn),$AI(s%Int32(2)),$AI(s÷Int32(2)),
            $AI(i-1),$AI(j-1),$AI(co)-$AI(1),$AI(cr),$AI(cc))
        output_mask=$mask
        acc=scale(c_i_j,α)
        if !iszero(β)
            prior=Shaders.coopmat_load_mapped(AcceleratedMatrix{Float32,16,16,Accumulator},
                pointer(C),output_map,output_mask)
            acc=Shaders.coopmat_add(acc,scale(prior,β))
        end
        if bias!==nothing
            b=Shaders.coopmat_load_mapped(AcceleratedMatrix{Float32,16,16,Accumulator},
                pointer(bias),ReferenceBiasMap(output_map),output_mask)
            acc=Shaders.coopmat_add(acc,b)
        end
        # Convert before the user's elementwise operation, matching gemm!'s
        # existing logical-half rounding contract.
        result=convert(AcceleratedMatrix{eltype(C),16,16,Accumulator},acc)
        if epi!==identity
            components=coopmat_length(AcceleratedMatrix{eltype(C),16,16,Accumulator})
            for component in Int32(0):components-Int32(1)
                result=coopmat_setcomp(result,component,epi(coopmat_getcomp(result,component)))
            end
        end
    end
end

function mapped_store_body(plan,AI)
    quote
        $(mapped_epilogue_value_body(plan,AI))
        Shaders.coopmat_store_mapped(pointer(C),result,output_map,output_mask)
    end
end

# A fragment copy atom groups the logical-M fragments specified by this recipe.
# Their scalar coordinates stay opaque here; KI's backend proves vectorability at run
# time unless the host proved it for the launch (`vector`, see vector_output).
bundle_store(results,maps,masks,vector::Bool)=vector ?
    :(Shaders.coopmat_store_bundle_mapped(pointer(C),$results,$maps,$masks,Shaders.ProvenVectorBundle())) :
    :(Shaders.coopmat_store_bundle_mapped(pointer(C),$results,$maps,$masks))
function mapped_epilogue_body(plan,AI,vector::Bool)
    p=params(plan_config(plan))
    results=Expr(:tuple,[Symbol(:copy_result_,i) for i in 1:p.STM]...)
    maps=Expr(:tuple,[Symbol(:copy_map_,i) for i in 1:p.STM]...)
    masks=Expr(:tuple,[Symbol(:copy_mask_,i) for i in 1:p.STM]...)
    quote
        Base.Cartesian.@nexprs $(p.STN) j -> begin
            Base.Cartesian.@nexprs $(p.STM) i -> begin
                $(mapped_epilogue_value_body(plan,AI))
                copy_result_i=result
                copy_map_i=output_map
                copy_mask_i=output_mask
            end
            $(bundle_store(results,maps,masks,vector))
        end
    end
end
