# Config sweep: every candidate that fits the device's shared memory and workgroup
# limits, timed on a few shapes. Returns (name, tflops per shape) sorted by geomean.
function sweep(d, cands, shapes; T = Float16)
    lim = Mantle.caps(d)
    out = []
    for (name, c) in cands
        MantleBLAS.smem_bytes(c) <= lim.sharedbudget && MantleBLAS.wgsize(c) <= lim.workgrouplimit && MantleBLAS.legal(c, T) || continue
        all(s -> s[1] % MantleBLAS.bm(c) == 0 && s[2] % MantleBLAS.bn(c) == 0 && s[3] % MantleBLAS.bk(c) == 0, shapes) || continue
        e = check(d, c, 2MantleBLAS.bm(c), 2MantleBLAS.bk(c), 2MantleBLAS.bn(c); Ta = T)
        e < 1e-3 || (push!(out, (name, :wrong, e)); continue)
        tf = [timecfg(d, c, s...; Ta = T) for s in shapes]
        push!(out, (name, round(exp(sum(log, tf) / length(tf)); digits = 1), tf))
    end
    sort(out; by = x -> x[2] isa Number ? -x[2] : 0.0)
end

coop_cands() = [("$(16STM*WM)x$(16STN*WN)x$(16KA) w$(WM*WN) pad$PAD st$ST", cfg(MantleBLAS.Coop, STM, STN, WM, WN, KA, PAD, true, ST))
    for (STM, STN, WM, WN) in ((4,4,2,2), (4,2,2,4), (2,4,4,2), (4,4,2,4), (4,4,4,2), (2,2,4,4), (4,8,2,2), (8,4,2,2), (2,4,2,2), (4,2,2,2), (8,8,2,2), (4,8,2,4),
                               (3,4,2,2), (3,4,4,2), (3,2,4,2), (3,2,2,4), (6,4,2,2))
    for KA in (1, 2, 4) for PAD in ((2,2), (0,6), (2,6)) for ST in (1, 2)]

fma_cands() = [("$(8TM*STM*WM)x$(8TN*STN*WN)x$(4KA) r$(TM)x$(TN) w$(WM*WN) st$ST", cfg(MantleBLAS.FMA{TM,TN}, STM, STN, WM, WN, KA, (1,1), true, ST))
    for (TM, TN) in ((2,2), (4,2), (2,4), (4,4), (8,4), (4,8)) for (STM, STN, WM, WN) in ((2,2,2,2), (1,1,2,2), (2,1,2,2), (1,2,2,2), (2,2,2,1), (1,1,4,2), (1,1,2,4), (2,2,1,2))
    for KA in (2, 4, 8) for ST in (1, 2)]
