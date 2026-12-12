# Mapped matrix memory operations in LOGICAL matrix coordinates, derived from the plan's
# tiled MMA (partitions.jl). No lane or fragment component index is inspected here;
# KI's backend owns the physical representation.

"""The output of one accumulator fragment: the tile's row and column of each element
(row, column) of the physical fragment, `M` and `N` the tiled MMA's output partition
([`partition_output`](@ref)) at the fragment's subgroup and index, and its element offset."""
struct OutputMap{M,N,I}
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
"The output map type of a tiled MMA, for generated code."
output_map_type(mma::TiledMMA,::Type{I}) where I = OutputMap{partition_output(mma)...,I}
@inline function matrix_coordinates(o::OutputMap{M,N},row,column) where {M,N}
    I=typeof(o.offset)
    accumulate_offset(o.tile_m,M,(o.wave_m,I(row),I(column),o.fragment_m)),
        accumulate_offset(o.tile_n,N,(o.wave_n,I(row),I(column),o.fragment_n))
end
@inline function (o::OutputMap)(row,column)
    r,c=matrix_coordinates(o,row,column)
    o.offset+r*o.row_stride+c*o.column_stride
end
"The bias element of each fragment element: its row's or column's ([`bias_index`](@ref))."
struct OutputBiasMap{M,D}
    output::M
    dimension::D
end
@inline function (m::OutputBiasMap)(r,c)
    row,column=matrix_coordinates(m.output,r,c)
    bias_index(m.dimension,row,column)
end
struct OutputBounds{Map,I}
    output::Map
    rows::I
    columns::I
end
@inline function (m::OutputBounds)(r,c)
    row,column=matrix_coordinates(m.output,r,c)
    row<m.rows && column<m.columns
end

"""Whether a subgroup's row fragments hold consecutive rows, the first a multiple of their
count, at every fragment element: what lets the epilogue store them as one vector."""
function bundled_output_rows(mma::TiledMMA)
    m=first(partition_output(mma)); stm=mma_params(mma).atoms[1]
    modes=layout_modes(m)
    last(modes)===Layout(stm,1) && all(d->d%stm==0,flatten_tuple(map(layout_stride,modes[1:end-1])))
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

mapped_matrix(plan)=mapped(plan.matrix)
operand_memory_layout(plan,op)=operand_memory_layout(plan.matrix,op,plan.copy_a.destination,plan.copy_b.destination)
shared_matrix_operands(plan) = atom_contract(mma_atom(plan.matrix)) isa SharedMatrixOperands
plan_scratch_bytes(plan) = epilogue_scratch(atom_contract(mma_atom(plan.matrix)), plan_tile(plan))
function mapped_multiply_body(plan)
    tile=plan_tile(plan); p=params(tile); I=p.I
    ma=QuoteNode(operand_memory_layout(plan,:A)); mb=QuoteNode(operand_memory_layout(plan,:B))
    wm,wn=subgroup_coordinates(plan.matrix,:s,I)
    b=quote
        map_b=MatrixMemoryMap($mb,($wn,$I(j-1),$I(kt-1)),oB*$I($(sharedwidth(tile))))
        physical_a_j=Shaders.coopmat_load_mapped($(fragment_type(plan.matrix,:B,Float16)),
            Mantle.retype_pointer(Float16,pointer(sB)),map_b)
    end
    a=quote
        map_a=MatrixMemoryMap($ma,($wm,$I(i-1),$I(kt-1)),oA*$I($(sharedwidth(tile))))
        physical_b_i=Shaders.coopmat_load_mapped($(fragment_type(plan.matrix,:A,Float16)),
            Mantle.retype_pointer(Float16,pointer(sA)),map_a)
    end
    # Logical A fragment i is the physical B operand of a transposed atom.
    MultiplyBody(a,b,:(c_i_j=$(fragment_product(plan.matrix,:physical_b_i,:physical_a_j,:c_i_j))),:A,(:physical_b,:physical_a))
end

function mapped_epilogue_value_body(plan,AI)
    mask=params(plan_tile(plan)).EXACT ? :(Shaders.unmasked_matrix_element) : :(OutputBounds(output_map,$AI(M),$AI(N)))
    wm,wn=subgroup_coordinates(plan.matrix,:s,Int32)
    accumulator=fragment_type(plan.matrix,:C,Float32); output=fragment_type(plan.matrix,:C,:(eltype(C)))
    quote
        output_map=$(output_map_type(plan.matrix,AI))($AI(tm),$AI(tn),$AI($wm),$AI($wn),
            $AI(i-1),$AI(j-1),$AI(co)-$AI(1),$AI(cr),$AI(cc))
        output_mask=$mask
        acc=scale(c_i_j,α)
        if !iszero(β)
            prior=Shaders.coopmat_load_mapped($accumulator,
                pointer(C),output_map,output_mask)
            acc=Shaders.coopmat_add(acc,scale(prior,β))
        end
        if bias!==nothing
            b=Shaders.coopmat_load_mapped($accumulator,
                pointer(bias),OutputBiasMap(output_map,biasdim),output_mask)
            acc=Shaders.coopmat_add(acc,b)
        end
        # Convert before the user's elementwise operation, matching gemm!'s
        # existing logical-half rounding contract.
        result=convert($output,acc)
        if epi!==identity
            components=coopmat_length($output)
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
    p=params(plan_tile(plan))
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
