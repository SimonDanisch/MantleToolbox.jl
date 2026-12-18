"""
SAM 2.1's single-image path: one encode per frame, one decode per click.

MatAnyone propagates a mask it is given; it does not find one. That is the whole
reason this is here — measured on both implementations, MatAnyone's matte tracks
its seed (IoU 0.95 falling to 0.82 over a clip) rather than segmenting the
subject, so the seed has to come from somewhere. SAM 2.1 is that somewhere, and
it is Apache 2.0, unlike SAM 3.

The split into two graphs is the interaction model, not an optimisation:

  * `encode` embeds a frame. It is the expensive half and depends only on the
    frame, so it runs once when the user starts marking.
  * `decode` turns points into masks against a cached embedding. It runs on every
    click, every drag, every added point — so it has to stay cheap enough that
    the overlay updates while the mouse moves.

Fusing them would re-embed the frame on every point, which is the difference
between a live preview and a progress bar.
"""

"""
    SAM2(graphs, weights; backend, res = 1024, maxpoints = 16)

`res` and `maxpoints` describe the graphs as exported: the encoder takes a
`res`-square image, the decoder has `maxpoints` point slots. They are checked
against the graph on construction rather than trusted, because getting either
wrong produces a shape error hundreds of ops deep instead of here.
"""
struct SAM2
    model::Model
    res::Int
    maxpoints::Int
    dims::NamedTuple
    # The `feats` tuple the handover buffers were last filled from. `encode`
    # sets it in the same call that fills them, so the key and the contents
    # cannot disagree, and `===` is a complete test: a replayed plan returns its
    # own output buffers, whose identity is stable across frames. `decode`
    # re-stages by copy on a miss.
    cachekey::Base.RefValue{Any}
    # The one `(point, label)` pair every click writes into. A drag is a prompt
    # per frame, so a fresh pair each time is the allocation; `decode` copies
    # from here into the recorded plan's own inputs.
    prompts::Base.RefValue{Any}

    # ── The buffers between the two graphs: `(; feat, prompt)`, created on first
    # use by [`handover`](@ref). Not plans — `Model` owns those now, one per
    # graph, and replays them. The name is kept because it is what the editor's
    # code reaches for.
    #
    # **Two graphs, not one.** A chain would put both in a single submission,
    # which is the right shape for "here is a picture and a click" and the wrong
    # one for an editor: it re-encodes per click, 300 ms where a decode is 4.
    plans::Base.RefValue{Any}

    # ── Policy. Fields rather than module-level `Ref`s (review finding 3): they
    # describe *this* model, so two of them can be configured differently and be
    # alive at once, and a test that changes one cannot leak into the next.

    # ── Reuse the decoder's dtype-converted inputs across clicks on one embedding.
    #
    # **Inert: the conversion happens in `encode`.** This gated a cache in
    # `decode` of the three encoder outputs converted to the decoder's dtypes.
    # `handover` owns persistent `feat` buffers and `encode` fills them per
    # frame, which is where the conversion belongs, so nothing reads this flag.
    # It stays in the signature for one
    # release, like `replaydecode`, so existing calls keep working. The
    # measurements that justified the cache still stand: 12.6 MB of device copies
    # per click if it were done in `decode`, +0.008 ms of actual time, and a
    # read-back on 2026-08-02 showing no decoder op writes into an input buffer
    # (cached and uncached decodes agree to `0.000e+00`).
    cacheinputs::Bool

    # ── How close two predicted IoUs have to be for `pick = :confident` to treat
    # them as a tie. 0.1 covers the cases measured; see [`segment`](@ref).
    segmenttie::Float32
end

function SAM2(graphs::AbstractDict, weights::AbstractDict;
              backend=nothing, device=nothing, res::Int=1024, maxpoints::Int=16,
              cacheinputs::Bool=true, replaydecode::Bool=true,
              segmenttie::Real=0.1f0)
    # Accepted and ignored: a plan replays by construction, so there is nothing
    # to switch off. Kept in the signature for one release so that callers
    # passing `replaydecode = false` — which was the documented way around the
    # capture fault — keep working instead of erroring.
    replaydecode || @warn "SAM2: `replaydecode = false` no longer does anything. " *
        "The decoder is a recorded Mantle plan, which holds references to " *
        "everything it names, so the capture/replay fault it worked around " *
        "cannot occur." maxlog = 1
    # Same story: the conversion this gated now happens in `encode`, per frame,
    # into the plan's own feature buffers.
    cacheinputs || @warn "SAM2: `cacheinputs = false` no longer does anything. " *
        "The dtype conversion it gated moved into `encode`, which writes the " *
        "handover buffers per frame." maxlog = 1
    # `record = true`: one plan per graph, replayed. See `record` in
    # DNNKernels for what a model has to satisfy — the one that applies here
    # is that no op may read device memory on the host mid-graph, and the
    # encoder's 16 `index.Tensor`s keep their index on the device for exactly
    # that reason.
    backend !== nothing && device !== nothing &&
        throw(ArgumentError("pass either `device` or `backend`, not both"))
    target = device === nothing ? (backend === nothing ? Mantle.Device() : backend) : device
    m = Model(graphs, weights; device = Mantle.todevice(target), record = true)
    enc, dec = m.graphs["sam2_encoder"], m.graphs["sam2_decoder"]
    # torch order, so the image is (n, c, y, x) and the point list (n, k, 2).
    img = enc.buffers[enc.inputs[1]].shape
    img[end] == res || error("encoder graph takes a $(img[end])-square image, not $res")
    pts = dec.buffers[dec.inputs[4]].shape
    pts[2] == maxpoints || error("decoder graph has $(pts[2]) point slots, not $maxpoints")
    SAM2(m, res, maxpoints, (res=res,), Ref{Any}(nothing), Ref{Any}(nothing),
         Ref{Any}(nothing),
         cacheinputs, Float32(segmenttie))
end

KernelAbstractions.get_backend(s::SAM2) = s.model.backend

"""
    encode(s, image) -> features

`image` is `(res, res, 3, 1)` in 0..1 RGB — the graph carries the ImageNet
normalisation, so this is a plain picture, not a pre-whitened tensor.

Returns all six encoder outputs; `decode` reads the first three and the rest are
the positional encodings the graph produced alongside them. Keep the whole tuple
between clicks: that *is* the cached embedding.
"""
function encode(s::SAM2, image)
    p = handover(s)
    # `call` copies the argument into the buffer its plan was recorded against,
    # so the caller's array is free to be a fresh one per frame, with no copy
    # arranged here.
    out = DNNKernels.call(s.model, "sam2_encoder", image; dims = s.dims)
    # The dtype handover, here rather than in `decode`: it is per *embedding*,
    # and the editor's shape is encode once and decode many. Caching a
    # conversion in `decode` arranges the same thing; doing it where the
    # conversion belongs needs no cache to be right.
    for i in 1:3
        p.feat[i] .= out[i]
    end
    s.cachekey[] = out
    out
end

"""
    handover(s) -> (; feat, prompt)

The buffers between the two graphs, created on first use and kept.

**Two graphs, not one.** `DNNKernels.Model` records a plan per graph and replays
it, which is the shape this package needs: a chain would re-encode on every
click, and an editor encodes once and decodes many.

`feat` exists because the two graphs disagree about dtype — the decoder declares
its three feature inputs in its own, and `encode` converts into these on the way
past. `prompt` is one pair rather than one per click because a click writes into
it in place; `DNNKernels.call` copies from here into the plan's own inputs, so
nothing downstream depends on these addresses.

Built through `DNNKernels.call`, which declares each graph into a Mantle plan
and replays it, and never by assembling passes here: Mantle has no `custom!`
(see the `Trace` docstring in `Mantle/src/graph/types.jl` — a `custom!` body
packed its arguments out of per-run scratch, so a recorded plan aimed at memory
the queue had since handed to somebody else). The declared path is the one
Horizon 32B is validated on.
"""
function handover(s::SAM2)
    h = s.plans[]
    h === nothing || return h
    # Whether an individual plan can be recorded is decided by `record!` when
    # that plan is built. `recordsplans(device)` has a narrower meaning: whether
    # `run!` must reject a recordable plan that has not been recorded. Metal
    # records eligible compute plans while answering false because it can also
    # walk plans it declines (for example plans containing draws).
    dec_g = s.model.graphs["sam2_decoder"]
    feat = ntuple(3) do i
        b = dec_g.buffers[dec_g.inputs[i]]
        a = KA.allocate(s.model.backend, b.dtype,
                        DNNKernels.evalshape(b.shape, s.dims)...)
        fill!(a, zero(b.dtype))
        a
    end
    pb = (KA.allocate(s.model.backend, Float32, 2, s.maxpoints, 1),
          KA.allocate(s.model.backend, Int32, s.maxpoints, 1))
    fill!(pb[1], 0f0)
    fill!(pb[2], Int32(-1))
    s.prompts[] = pb
    s.plans[] = (; feat, prompt = pb)
end


"""
    decode(s, feats, point, label) -> (masks, iou)

`point` is `(2, k, 1)` in the model's own `res`-square pixel coordinates and
`label` is `(k, 1)` of `Int32`. Both are reversed-layout, like everything else
here.

`masks` is `(256, 256, 3, 1)` of **logits**, not probabilities: SAM thresholds at
0, so `mask > 0` is the mask and the magnitude is a soft edge worth keeping when
the result is about to be resampled. `iou` is `(3, 1)`, the model's own estimate
of how good each of the three is.
"""
function decode(s::SAM2, feats, point, label; replay::Bool = true)
    p = handover(s)
    # The handover buffers hold the embedding in the decoder's dtypes, so
    # anything that is not already in them has to be staged. `encode` leaves the
    # current embedding there and records it as the key, so the editor's path —
    # click again on the frame just encoded — stages nothing. A decode against
    # some *other* feats tuple copies, which is what a per-click conversion
    # would do unconditionally.
    #
    # `===` is enough only because the key is set by the same call that fills
    # the buffers: compared against a tuple the encoder has since overwritten in
    # place, identity holds while the numbers have changed.
    if feats !== nothing && s.cachekey[] !== feats
        for i in 1:3
            p.feat[i] .= feats[i]
        end
        s.cachekey[] = feats
    end
    # Likewise the prompt: `prompt` writes into this pair in place, so this
    # copies only when a caller passed something else.
    pb = s.prompts[]
    point === pb[1] || copyto!(pb[1], point)
    label === pb[2] || copyto!(pb[2], label)

    # `clampattn` is the decoder's business and no one else's: its attentions are
    # 23 tokens and want the padded cooperative-matrix path, while the encoder
    # has six `Lq = 16` calls that would go along at 50% waste and cost +2.12 ms
    # of encode for nothing. Measured interleaved on the autocast export: decode
    # 8.24 -> 4.22 ms with the clamp, encode 118.63 -> 120.75. (Those
    # milliseconds are an RTX 4000 Ada's; the Radeon 8060S APU runs the same
    # encode in ~270 ms — the gap is the card, not a regression.) A plan per
    # graph is what lets the two disagree about it: `call` keys its recording on
    # `clampattn`, so the encoder's and the decoder's are separate plans.
    DNNKernels.call(s.model, "sam2_decoder", p.feat[1], p.feat[2], p.feat[3],
                    pb[1], pb[2]; dims = s.dims, clampattn = true)
end

"""
    prompt(s, points, labels) -> (point, label)

Build the decoder's two prompt tensors from `k <= maxpoints` points.

`points` are `(x, y)` in **normalized frame coordinates**, 0..1 with the origin
top-left, which is what a click on the preview gives after the canvas matrices
have had their say. `labels` are `true` for foreground and `false` for
background.

Unused slots are filled with label -1. The prompt encoder emits learned
embeddings for those slots, which still participate in decoder attention.
An export with one prompt slot matches a single-point image prediction.
"""
function prompt(s::SAM2, points, labels)
    k = length(points)
    k == length(labels) || error("$(k) points but $(length(labels)) labels")
    k <= s.maxpoints || error("$k points, but the decoder graph has $(s.maxpoints) slots")
    xy = zeros(Float32, 2, s.maxpoints, 1)
    lb = fill(Int32(-1), s.maxpoints, 1)
    for (i, p) in enumerate(points)
        xy[1, i, 1] = Float32(p[1] * s.res)
        xy[2, i, 1] = Float32(p[2] * s.res)
        lb[i, 1] = labels[i] ? Int32(1) : Int32(0)
    end
    # Written into ONE persistent pair, not a fresh one per click: a drag is a
    # prompt a frame, and this is the allocation that would be. `handover`
    # creates it, so asking it here is also what guarantees it exists.
    handover(s)                 # creates the pair if this is the first prompt
    pb = s.prompts[]
    copyto!(pb[1], xy)
    copyto!(pb[2], lb)
    pb
end


"""
    segment(s, feats, points, labels; pick = :best) -> (mask, score)

One decode, resolved to a single 256x256 logit plane.

`pick` selects among SAM's three proposals:

  * `:best` — highest predicted IoU. **SAM's own convention**, and what
    `SAM2ImagePredictor` does; kept exactly so, so that parity against PyTorch
    means what it says.
  * `:confident` — highest predicted IoU, but a near-tie is broken by the
    strongest logits. See below.
  * `1`, `2`, `3` — that proposal outright, which is what a "cycle through the
    alternatives" control in the UI would do. The ambiguity of a single click (a
    stripe, the jacket, the person) is real, and resolving it by argmax forever
    would throw away the reason the model returns three.

**Why `:confident` exists.** Predicted IoU and logit magnitude disagree, and when
they do, argmax picks a mask that is barely above threshold everywhere and so
comes out speckled. Measured on a real editor frame, three clicks, and confirmed
identical in PyTorch (so this is SAM's behaviour, not a porting artifact):

    click         proposal  predicted IoU  max logit  boundary/compact
    (0.55, 0.50)     2          0.478         5.09         3.6x
                     3          0.516         1.55        13.6x   <- :best takes this
    (0.50, 0.30)     2          0.913         1.92         8.4x   <- :best takes this
                     3          0.904         5.98         6.2x

A 0.04 and a 0.009 difference in a *predicted* score, against 3x the logit
magnitude and half the boundary. For a matte seed that is the wrong trade: the
seed is what MatAnyone propagates for the length of the clip, and it is thresholded
at zero, so a mask that hovers at zero fragments the moment it is resampled to
frame resolution.
"""
function segment(s::SAM2, feats, points, labels; pick=:best)
    pt, lb = prompt(s, points, labels)
    masks, iou = decode(s, feats, pt, lb)
    scores = Array(iou)[:, 1]
    i = if pick === :best
        argmax(scores)
    elseif pick === :confident
        best = maximum(scores)
        near = findall(>=(best - s.segmenttie), scores)
        # ONE download of all three planes (768 KB), not one per candidate. Each
        # download drains the batch this decode was recorded into, and repeatedly
        # draining a queue that is still being written is how the decode path
        # reaches `vkWaitSemaphores` timeouts.
        h = Array(masks)
        near[argmax(maximum(view(h, :, :, k, 1)) for k in near)]
    else
        Int(pick)
    end
    (view(masks, :, :, i, 1), scores[i])
end

"""The point slots of decoder graph `name`: its prompt holds exactly that many points."""
pointslots(s::SAM2, name::AbstractString) =
    s.model.graphs[name].buffers[s.model.graphs[name].inputs[5]].shape[end]

# Decoder `k`'s prompt from the page's: its first `k` points scaled from 0..1 to
# the model's pixels, and its flag, set when the page gave exactly `k` points.
function prompt_kernel!(pts, lab, flag, points, labels, count, res::Float32)
    i = Int(KI.get_global_id().x)
    k = length(lab)
    i <= k || return nothing
    @inbounds pts[1, i, 1] = points[1, i] * res
    @inbounds pts[2, i, 1] = points[2, i] * res
    @inbounds lab[i, 1] = labels[i]
    if i == 1
        @inbounds flag[1] = count[1] == k ? Int32(1) : Int32(0)
    end
    return nothing
end

# The page's mask: proposal `proposal[1]`, or the best scored for 0, bilinear at
# each pixel centre as SAM's postprocessing resizes logits, tinted where positive.
function overlay_kernel!(out, masks, scores, proposal)
    id = KI.get_global_id()
    x, y = Int(id.x), Int(id.y)
    w, h = size(out)
    x <= w && y <= h || return nothing
    k = Int(@inbounds proposal[1])
    if !(1 <= k <= 3)
        k = 1
        for j in 2:3
            @inbounds scores[j] > scores[k] && (k = j)
        end
    end
    rw, rh = size(masks, 1), size(masks, 2)
    u = clamp((x - 0.5f0) * (Float32(rw) / w) - 0.5f0, 0.0f0, Float32(rw - 1))
    v = clamp((y - 0.5f0) * (Float32(rh) / h) - 0.5f0, 0.0f0, Float32(rh - 1))
    a, b = unsafe_trunc(Int, u), unsafe_trunc(Int, v)
    c, d = min(a + 1, rw - 1), min(b + 1, rh - 1)
    fu, fv = u - a, v - b
    @inbounds top = masks[a + 1, b + 1, k, 1] * (1.0f0 - fu) + masks[c + 1, b + 1, k, 1] * fu
    @inbounds bottom = masks[a + 1, d + 1, k, 1] * (1.0f0 - fu) + masks[c + 1, d + 1, k, 1] * fu
    byte(n) = reinterpret(N0f8, UInt8(n))
    @inbounds out[x, y] = top * (1.0f0 - fv) + bottom * fv > 0.0f0 ?
        RGBA{N0f8}(byte(95), byte(232), byte(172), byte(130)) : RGBA{N0f8}(byte(0), byte(0), byte(0), byte(0))
    return nothing
end

function widen_kernel!(out, x)
    i = Int(KI.get_global_id().x)
    i <= length(out) && (@inbounds out[i] = Float32(x[i]))
    return nothing
end

"""
    graph(s, dims) -> (; plan, inputs, outputs, buffers)

SAM 2.1 on one `dims`-sized frame as one recorded plan: the form `Mantle.export!`
writes for a web page. The encoder sits in a region gated by `inputs.encode`: a
run with 1 embeds `image`, a run with 0 decodes against the embedding the last
encode left. So a new picture costs an encode and a click only a decode, as
with [`encode`](@ref) and [`decode`](@ref).

  * `image`: the frame, `RGBA{N0f8}` in the layout of a canvas's `ImageData`.
  * `points`: `(2, n)` `Float32`, each point's `(x, y)` in 0..1 of the frame,
    origin top-left; `labels`: `n` `Int32`, 1 to include and 0 to exclude;
    `count`: how many of them are given.
  * `proposal`: which of the three masks `overlay` shows, 1 to 3, or 0 for the
    one with the best score.
  * `overlay`: that mask at the frame's size, `RGBA{N0f8}`, tinted inside and
    clear outside; `masks`: the three proposals' logits, `(r, r, 3, 1)`
    `Float32` (positive inside); `scores`: their predicted IoUs.

The model has a decoder graph per number of points (`sam2_decoder`,
`sam2_decoder_2`, ...), each holding exactly that many. All of them are in the
plan, and each runs only when `count` is its number, so a prompt is decoded the
way SAM decodes that many points. `n` is the largest of them.
"""
function graph(s::SAM2, dims::NTuple{2, Int})
    dev = s.model.device
    enc = s.model.graphs["sam2_encoder"]
    decoders = sort!([n for n in keys(s.model.graphs) if startswith(n, "sam2_decoder")]; by = n -> pointslots(s, n))
    smallest = s.model.graphs[decoders[1]]
    shape(g, id) = Tuple(DNNKernels.evalshape(g.buffers[id].shape, s.dims))
    buffer(g, id) = Mantle.Buffer(dev, g.buffers[id].dtype, shape(g, id))
    n = pointslots(s, last(decoders))
    image = Mantle.Buffer(dev, RGBA{N0f8}, dims)
    encode, count, proposal = Mantle.Buffer(dev, Int32[1]), Mantle.Buffer(dev, Int32[0]), Mantle.Buffer(dev, Int32[0])
    overlay = Mantle.Buffer(dev, RGBA{N0f8}, dims)
    points, labels = Mantle.Buffer(dev, zeros(Float32, 2, n)), Mantle.Buffer(dev, zeros(Int32, n))
    planar = buffer(enc, only(enc.inputs))
    feats = Tuple(buffer(smallest, id) for id in smallest.inputs[1:3])
    logits, quality = (buffer(smallest, id) for id in smallest.outputs)
    masks, scores = Mantle.Buffer(dev, Float32, size(logits)), Mantle.Buffer(dev, Float32, size(quality))
    prompts = [(buffer(s.model.graphs[d], s.model.graphs[d].inputs[4]), buffer(s.model.graphs[d], s.model.graphs[d].inputs[5]),
                Mantle.Buffer(dev, Int32[0])) for d in decoders]
    # One array object per buffer in every pass: the graph orders passes by them.
    st = Mantle.storage
    frame, gate, given, xy, marks, resized = map(st, (image, encode, count, points, labels, planar))
    feat, logit, iou, mask, score = map(st, feats), st(logits), st(quality), st(masks), st(scores)
    pick, tinted = st(proposal), st(overlay)
    g = Mantle.Graph(dev)
    Mantle.repeat!(g, 1, gate) do _
        GPUFiltering.resizeplanar!(g, resized, frame)
        DNNKernels.emitgraph!(g, s.model, "sam2_encoder"; dims = s.dims, inputs = Dict(only(enc.inputs) => resized),
                              outputs = Dict(zip(enc.outputs[1:3], feat)))
    end
    for (name, prompt) in zip(decoders, prompts)
        dec = s.model.graphs[name]
        pts, lab, flag = map(st, prompt)
        Mantle.dispatch!(g, prompt_kernel!, (pts, lab, flag, xy, marks, given, Float32(s.res)), length(lab);
                         name = "$name prompt")
        Mantle.repeat!(g, 1, flag) do _
            DNNKernels.emitgraph!(g, s.model, name; dims = s.dims, inputs = Dict(zip(dec.inputs, (feat..., pts, lab))),
                                  outputs = Dict(zip(dec.outputs, (logit, iou))))
        end
    end
    Mantle.dispatch!(g, widen_kernel!, (mask, logit), length(mask); name = "sam2 masks")
    Mantle.dispatch!(g, widen_kernel!, (score, iou), length(score); name = "sam2 scores")
    Mantle.dispatch!(g, overlay_kernel!, (tinted, mask, score, pick), dims; group = (16, 16), name = "sam2 overlay")
    plan = Mantle.Plan(g)
    Mantle.record!(plan)
    return (; plan, inputs = (; image, encode, points, labels, count, proposal), outputs = (; overlay, masks, scores),
            buffers = (planar, feats..., logits, quality, Iterators.flatten(prompts)...))
end
