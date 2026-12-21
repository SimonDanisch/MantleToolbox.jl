# SAM2Runner

[SAM 2.1](https://github.com/facebookresearch/sam2) (large) click-to-segment on
Lava. Apache-2.0.

## Use

```julia
using SAM2Runner, FileIO

m = SAM2Runner.model()               # or model(; device = Mantle.Device("radeon"))
img = load("fox.jpg")
mask = m(img, [(row = 0.55, column = 0.5, include = true)])          # one click
mask = m(img, [(row = 0.7, column = 0.68, include = true),
               (row = 0.52, column = 0.675, include = true)])       # several on one object
mask = m(img, [(row = 0.1, column = 0.35, include = true),
               (row = 0.3, column = 0.35, include = false)])        # one point outside
close(m)
```

| argument | |
|---|---|
| `image` | any colour image |
| `points` | up to 16 clicks: `row` and `column` from 0 to 1, origin top left, and whether the point is on the object |

Returns a `Matrix{UInt8}` of the image's size, `0xff` inside the object. The model
keeps the image's encoding, so further clicks on the same image skip the
encoder.

## Examples

Inputs are the [Qwen-Image](../QwenImageRunner/README.md) examples. Red dots are
clicks on the object, the grey one marks a point outside it.

<table>
<tr><td><img src="../media/sam2/fox.jpg" width="640"></td></tr>
<tr><td>One click on the chest.</td></tr>
<tr><td><img src="../media/sam2/mechanic.jpg" width="640"></td></tr>
<tr><td>Two clicks, body and face: one alone leaves holes in the hair.</td></tr>
<tr><td><img src="../media/sam2/airship.jpg" width="640"></td></tr>
<tr><td>The balloon in, its mast out.</td></tr>
</table>

A click on a new 640x640 frame, encoder included, takes **0.16 to 0.17 s** on a
Radeon 8060S (RADV, 2026-09-30). Loading the model takes about 15 s, most of it
the weight upload and the graph passes.

## Assets

| artifact | size | |
|---|---|---|
| `sam2-large` | 943 MB | graphs and weights, downloaded on first use |
| `sam2-large-refs` | 1.2 GB | PyTorch activations for the layer-by-layer test only |

The test suite checks the encoder and decoder against PyTorch node by node.
One encoder node, `add_129`, is a pinned known mismatch; its band moved when
Lava started marking fp16 round trips `NoContraction` (see the comment in
`test/runtests.jl`).
