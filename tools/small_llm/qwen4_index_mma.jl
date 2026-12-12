const INDEX_MMA_ROWS = 64
const INDEX_MMA_QUERIES = 4
const INDEX_MMA_DEPTH = 32
const INDEX_MMA_STRIDE = INDEX_MMA_DEPTH ÷ 2 + 4
const INDEX_MMA_PAIR = NTuple{2,VecElement{Float16}}
const INDEX_MMA_BYTES =
    sizeof(INDEX_MMA_PAIR) * INDEX_MMA_STRIDE * (INDEX_MMA_ROWS + 2INDEX_MMA_QUERIES * INDEX_HEADS) +
    sizeof(Float32) * INDEX_MMA_ROWS * (2 + INDEX_MMA_QUERIES * INDEX_HEADS)

function packed_index_mma!(scores, keys, scales, queries, positions)
    weights = KI.localmemory(INDEX_MMA_PAIR, Val((INDEX_MMA_STRIDE, INDEX_MMA_ROWS)))
    hi = KI.localmemory(INDEX_MMA_PAIR, Val((INDEX_MMA_STRIDE, INDEX_MMA_QUERIES * INDEX_HEADS)))
    lo = KI.localmemory(INDEX_MMA_PAIR, Val((INDEX_MMA_STRIDE, INDEX_MMA_QUERIES * INDEX_HEADS)))
    key_scales = KI.localmemory(Float32, Val((INDEX_MMA_ROWS,)))
    correction_scales = KI.localmemory(Float32, Val((INDEX_MMA_ROWS,)))
    product = KI.localmemory(Float32, Val((INDEX_MMA_ROWS, INDEX_MMA_QUERIES * INDEX_HEADS)))
    lane = Int32(KI.get_local_id().x - 1)
    warp = Int32(KI.get_sub_group_id() - 1)
    tile = Int32(KI.get_group_id().x - 1)
    first_token = Int32(KI.get_group_id().y - 1) * Int32(INDEX_MMA_QUERIES)
    tile_stride = Int32(KI.get_num_groups().x) * Int32(INDEX_MMA_ROWS)
    last_row = (@inbounds positions[first_token + Int32(INDEX_MMA_QUERIES)]) ÷ Int32(POOL)
    Atile = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixA}
    Btile = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixB}
    Ctile = Mantle.AcceleratedMatrix{Float32,16,16,Mantle.Accumulator}
    for offset in (tile * Int32(INDEX_MMA_ROWS)):tile_stride:last_row - Int32(1)
        acc = zero(Ctile)
        for depth in Int32(0):Int32(INDEX_MMA_DEPTH):Int32(INDEX_WIDTH-1)
            for i in lane:Int32(WORKGROUP):Int32(INDEX_MMA_ROWS * INDEX_MMA_DEPTH ÷ 4 - 1)
                row = i ÷ Int32(INDEX_MMA_DEPTH ÷ 4)
                word = i % Int32(INDEX_MMA_DEPTH ÷ 4)
                address = min(offset + row + Int32(1), last_row)
                packed = @inbounds keys[(depth >> 2) + word + Int32(1), address]
                @inbounds begin
                    weights[(word << 1) + Int32(1), row + Int32(1)] =
                        (VecElement(Float16(signed_byte(packed, Int32(0)))),
                         VecElement(Float16(signed_byte(packed, Int32(1)))))
                    weights[(word << 1) + Int32(2), row + Int32(1)] =
                        (VecElement(Float16(signed_byte(packed, Int32(2)))),
                         VecElement(Float16(signed_byte(packed, Int32(3)))))
                    if word == 0
                        scale = Float32(scales[(depth >> 5) + Int32(1), address])
                        key_scales[row + Int32(1)] = scale
                        correction_scales[row + Int32(1)] = scale * 0.00048828125f0
                    end
                end
            end
            for i in lane:Int32(WORKGROUP):Int32(INDEX_MMA_DEPTH * INDEX_MMA_QUERIES * INDEX_HEADS ÷ 2 - 1)
                col = i ÷ Int32(INDEX_MMA_DEPTH ÷ 2)
                at = i % Int32(INDEX_MMA_DEPTH ÷ 2)
                pos = (first_token * Int32(INDEX_HEADS) + col) * Int32(INDEX_WIDTH) +
                      depth + (at << 1)
                @inbounds begin
                    a, b = queries[pos + Int32(1)], queries[pos + Int32(2)]
                    ah, bh = Float16(a), Float16(b)
                    al = Float16((a - Float32(ah)) * 2048f0)
                    bl = Float16((b - Float32(bh)) * 2048f0)
                    hi[at + Int32(1), col + Int32(1)] = (VecElement(ah), VecElement(bh))
                    lo[at + Int32(1), col + Int32(1)] = (VecElement(al), VecElement(bl))
                end
            end
            KI.barrier()
            main, residual = zero(Ctile), zero(Ctile)
            Base.Cartesian.@nexprs 2 t -> begin
                at = Int32(8(t-1) + 1)
                row = warp * Int32(16 * INDEX_MMA_STRIDE) + at
                a = Atile(weights, row, Int32(INDEX_MMA_STRIDE), Val(true))
                b = Btile(hi, at, Int32(INDEX_MMA_STRIDE))
                db = Btile(lo, at, Int32(INDEX_MMA_STRIDE))
                main = muladd(a, b, main)
                residual = muladd(a, db, residual)
            end
            # Q8 codes fit exactly in FP16. Retain the original FP32 product
            # scale and the residual of each query's FP16 conversion.
            row = warp * Int32(16) + Int32(1)
            scale = Ctile(key_scales, row, Int32(0))
            correction = Ctile(correction_scales, row, Int32(0))
            acc = Mantle.coopmat_add(acc, Mantle.coopmat_mul(main, scale))
            acc = Mantle.coopmat_add(acc, Mantle.coopmat_mul(residual, correction))
            KI.barrier()
        end
        copyto!(product, warp * Int32(16) + Int32(1), Int32(INDEX_MMA_ROWS), acc)
        KI.barrier()
        for i in lane:Int32(WORKGROUP):Int32(INDEX_MMA_ROWS * INDEX_MMA_QUERIES - 1)
            row = i % Int32(INDEX_MMA_ROWS) + Int32(1)
            query = i ÷ Int32(INDEX_MMA_ROWS)
            token = first_token + query + Int32(1)
            if offset + row <= (@inbounds positions[token]) ÷ Int32(POOL)
                col = query * Int32(INDEX_HEADS)
                score = 0f0
                for head in Int32(1):Int32(INDEX_HEADS)
                    score += max(0f0, @inbounds(product[row, col + head]))
                end
                @inbounds scores[offset + row, token] = score * INDEX_SCALE
            end
        end
        KI.barrier()
    end
    return nothing
end
