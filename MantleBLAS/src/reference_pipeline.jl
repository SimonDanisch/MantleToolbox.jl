# Lower the reference schedule through the same structured copy programs and
# mapped matrix vocabulary as the ordinary plan kernel. All callbacks execute
# at generation time. No backend opcode or physical fragment is exposed here.
function reference_pipeline_body(plan, LA, LB, VA, VB, TA, TB, NA, NB, AI,
                                 phase_boundary::Expr)
    cfg=plan_config(plan);p=params(cfg);I=p.I
    p.EXACT && p.ST==1 && p.KA in (1,2) && (p.STM,p.STN)==(4,4) ||
        throw(UnsupportedPlan("reference pipeline lowering requires exact one-buffer K16/K32 four-by-four atoms"))
    mapped_matrix(plan) || throw(UnsupportedPlan("reference pipeline requires mapped matrix operands"))
    copies_a=planned_copy_program(plan,:A,LA,VA ? :vec : :plain,TA,NA,AI)
    copies_b=planned_copy_program(plan,:B,LB,VB ? :vec : :plain,TB,NB,AI)
    schedule=reference_pipeline_schedule(phases=p.KA,copies_a=length(copies_a.fetches),
                                         copies_b=length(copies_b.fetches))
    choose(op)=op===:A ? copies_a : copies_b
    read_global(op,copy,tile)=quote
        kf=$(traversal_source_k(plan,:(k0+$I($(tile*bk(cfg))))))
        $(choose(op).fetches[copy+1])
    end
    write_shared(op,copy,buffer,tile)=begin
        buffer==0 || throw(UnsupportedPlan("reference lowering has one shared buffer"))
        quote
            off=$I(0)
            $(choose(op).stores[copy+1])
        end
    end
    load_operand(op,phase,fragment,slot,buffer)=begin
        slot==buffer==0 || throw(UnsupportedPlan("reference lowering has one operand slot and shared buffer"))
        name=Symbol(:pipeline_,op,:_,fragment)
        if op===:A
            layout=QuoteNode(reference_operand_layout(plan.copy_a.destination,:A))
            quote
                operand_map=MatrixMemoryMap($layout,(s%$I(2),$I($fragment),$I($phase)),$I(0))
                $name=KI.coopmat_load_mapped(AcceleratedMatrix{Float16,16,16,MatrixB},
                    Mantle.retype_pointer(Float16,pointer(sA)),operand_map)
            end
        else
            layout=QuoteNode(reference_operand_layout(plan.copy_b.destination,:B))
            quote
                operand_map=MatrixMemoryMap($layout,(s÷$I(2),$I($fragment),$I($phase)),$I(0))
                $name=KI.coopmat_load_mapped(AcceleratedMatrix{Float16,16,16,MatrixA},
                    Mantle.retype_pointer(Float16,pointer(sB)),operand_map)
            end
        end
    end
    matrix_update(phase,row,column,slot)=begin
        a=Symbol(:pipeline_A_,row); b=Symbol(:pipeline_B_,column)
        c=Symbol(:c_,row+1,:_,column+1)
        :($c=muladd($b,$a,$c))
    end
    # The final phase is followed by the shared publication barrier or output;
    # only a phase that reuses the operand slot needs this compiler constraint.
    boundary(phase,slot)=phase+1<schedule.phases ? phase_boundary : nothing
    emitters=(;read_global,write_shared,load_operand,matrix_update,phase_boundary=boundary)
    # gemm_body already emits setup from these same copy programs once per tile.
    loop=pipeline_body(schedule,bk(cfg),I,emitters)
    quote
        $(traversal_setup(plan))
        $loop
    end
end
