const EXPERT_MMA_ROWS = 64
const EXPERT_MMA_COLS = 16
const EXPERT_MMA_DEPTH = 32
const EXPERT_MMA_GROUP = 128
const EXPERT_MMA_STRIDE = EXPERT_MMA_DEPTH ÷ 2 + 4
const EXPERT_MMA_PAIR = NTuple{2,VecElement{Float16}}
const EXPERT_MMA_BYTES =
    sizeof(EXPERT_MMA_PAIR) * EXPERT_MMA_STRIDE * (EXPERT_MMA_ROWS + 2EXPERT_MMA_COLS) +
    sizeof(Float32) * EXPERT_MMA_ROWS * (2 + EXPERT_MMA_COLS)

@inline function iq3_half_codes(word, signs)
    return ntuple(Val(4)) do i
        code = Int32((word >> (8 * (i - 1))) & UInt32(255))
        signed = ifelse(((signs >> (i - 1)) & UInt32(1)) != 0, -code, code)
        VecElement(Float16(signed))
    end
end

function packed_expert_mma!(out, packed, xhi, xlo, order, offsets, grids,
                            k::Int32, m::Int32, stride::Int32, topk::Int32, format,
                            ::Val{PER_EXPERT}) where {PER_EXPERT}
    codes = KI.localmemory(EXPERT_MMA_PAIR, Val((EXPERT_MMA_STRIDE, EXPERT_MMA_ROWS)))
    hi = KI.localmemory(EXPERT_MMA_PAIR, Val((EXPERT_MMA_STRIDE, EXPERT_MMA_COLS)))
    lo = KI.localmemory(EXPERT_MMA_PAIR, Val((EXPERT_MMA_STRIDE, EXPERT_MMA_COLS)))
    scales = KI.localmemory(Float32, Val((EXPERT_MMA_ROWS,)))
    residual_scales = KI.localmemory(Float32, Val((EXPERT_MMA_ROWS,)))
    product = KI.localmemory(Float32, Val((EXPERT_MMA_ROWS, EXPERT_MMA_COLS)))
    lane = Int32(KI.get_local_id().x - 1)
    warp = Int32(KI.get_sub_group_id() - 1)
    row_base = Int32(KI.get_group_id().x - 1) * Int32(EXPERT_MMA_ROWS)
    expert = Int32(KI.get_group_id().y - 1)
    first = @inbounds offsets[expert + Int32(1)]
    stop = @inbounds offsets[expert + Int32(2)]
    weight_base = expert * m + row_base
    Atile = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixA}
    Btile = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixB}
    Ctile = Mantle.AcceleratedMatrix{Float32,16,16,Mantle.Accumulator}
    for column in first:Int32(EXPERT_MMA_COLS):stop-Int32(1)
        acc = zero(Ctile)
        for depth in Int32(0):Int32(EXPERT_MMA_DEPTH):k-Int32(1)
            for i in lane:Int32(EXPERT_MMA_GROUP):Int32(EXPERT_MMA_ROWS * EXPERT_MMA_DEPTH ÷ 4 - 1)
                row = i ÷ Int32(EXPERT_MMA_DEPTH ÷ 4)
                at = (i % Int32(EXPERT_MMA_DEPTH ÷ 4)) << 2
                word, signs, scale = iq3_word(format, packed, (weight_base + row) * stride,
                                             depth + at, grids...)
                a, b, c, d = iq3_half_codes(word, signs)
                @inbounds begin
                    codes[(at >> 1) + Int32(1), row + Int32(1)] = (a, b)
                    codes[(at >> 1) + Int32(2), row + Int32(1)] = (c, d)
                    if at == 0
                        scales[row + Int32(1)] = scale
                        residual_scales[row + Int32(1)] = scale * inv(PROMPT_RESIDUAL_SCALE)
                    end
                end
            end
            for i in lane:Int32(EXPERT_MMA_GROUP):Int32(EXPERT_MMA_COLS * EXPERT_MMA_DEPTH ÷ 2 - 1)
                col = i ÷ Int32(EXPERT_MMA_DEPTH ÷ 2)
                at = i % Int32(EXPERT_MMA_DEPTH ÷ 2)
                slot = @inbounds order[min(column + col + Int32(1), stop)]
                input_col = PER_EXPERT ? slot : slot ÷ topk
                offset = input_col * k + depth + (at << 1)
                @inbounds begin
                    hi[at + Int32(1), col + Int32(1)] =
                        (VecElement(xhi[offset + Int32(1)]), VecElement(xhi[offset + Int32(2)]))
                    lo[at + Int32(1), col + Int32(1)] =
                        (VecElement(xlo[offset + Int32(1)]), VecElement(xlo[offset + Int32(2)]))
                end
            end
            KI.barrier()
            main, residual = zero(Ctile), zero(Ctile)
            Base.Cartesian.@nexprs 2 t -> begin
                at = Int32(8(t-1) + 1)
                row = warp * Int32(16 * EXPERT_MMA_STRIDE) + at
                a = Atile(codes, row, Int32(EXPERT_MMA_STRIDE), Val(true))
                b = Btile(hi, at, Int32(EXPERT_MMA_STRIDE))
                db = Btile(lo, at, Int32(EXPERT_MMA_STRIDE))
                main = muladd(a, b, main)
                residual = muladd(a, db, residual)
            end
            # The signed codes are represented exactly in FP16. Apply the
            # original per-block scale after the dot product, in Float32.
            at = warp * Int32(16) + Int32(1)
            scale = Ctile(scales, at, Int32(0))
            rscale = Ctile(residual_scales, at, Int32(0))
            acc = Mantle.coopmat_add(acc, Mantle.coopmat_mul(main, scale))
            acc = Mantle.coopmat_add(acc, Mantle.coopmat_mul(residual, rscale))
            KI.barrier()
        end
        copyto!(product, warp * Int32(16) + Int32(1), Int32(EXPERT_MMA_ROWS), acc)
        KI.barrier()
        for i in lane:Int32(EXPERT_MMA_GROUP):Int32(EXPERT_MMA_ROWS * EXPERT_MMA_COLS - 1)
            col = i ÷ Int32(EXPERT_MMA_ROWS)
            if column + col < stop
                row = row_base + i % Int32(EXPERT_MMA_ROWS)
                slot = @inbounds order[column + col + Int32(1)]
                @inbounds out[slot * m + row + Int32(1)] = product[i + Int32(1)]
            end
        end
        KI.barrier()
    end
    return nothing
end

function grouped_prompt_mma!(g, out, weights, x, grids, order, offsets; name, per_expert)
    m, topk, _ = size(out)
    xhi = Mantle.Transient.Buffer(g, Float16, size(x))
    xlo = Mantle.Transient.Buffer(g, Float16, size(x))
    Mantle.dispatch!(g, split_prompt_input!, (xhi, xlo, x), 128cld(length(x),128);
                    group=128, name=name*".pack")
    function project(dest, weight, label)
        Mantle.dispatch!(g, packed_expert_mma!,
            (dest, weight.data, xhi, xlo, order, offsets, grids, Int32(weight.width), Int32(m),
             Int32(weight.row_stride), Int32(topk), weight_format(weight), Val(per_expert)),
            (EXPERT_MMA_GROUP * (m ÷ EXPERT_MMA_ROWS), length(offsets)-1);
            group=(EXPERT_MMA_GROUP,1), name=label)
    end
    if length(weights) == 1
        return project(out, only(weights), name)
    end
    gate = Mantle.Transient.Buffer(g, Float32, size(out))
    up = Mantle.Transient.Buffer(g, Float32, size(out))
    project(gate, weights[1], name * ".gate")
    project(up, weights[2], name * ".up")
    return Mantle.dispatch!(g, prompt_swiglu!, (out, gate, up), 128cld(length(out),128);
                            group=128, name=name * ".swiglu")
end
