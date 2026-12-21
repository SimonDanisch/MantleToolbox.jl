# NeuralLUTRunner

[Image-Adaptive 3D LUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT) on
Lava: a CNN of under 600K parameters looks at a frame, predicts a 33³ colour
lookup table for it and grades the frame with it. Apache-2.0.

## Use

```julia
using NeuralLUTRunner, FileIO

m = NeuralLUTRunner.model()          # or model(; device = Mantle.Device("radeon"))
graded = m(load("harbor.jpg"))       # the same size as the input
close(m)
```

| argument | |
|---|---|
| `image` | any colour image |

The classifier sees the frame at 256x256, so a call costs about the same at any
resolution.

## Examples

The checkpoint is upstream's FiveK sRGB enhancer, trained to turn flat, dark
camera output into a retouched photo. So the Qwen-Image examples are first made
flat and cool (brightness -0.15, contrast 0.7, saturation 0.7, temperature
-0.3), and the predicted table has to undo that:

<img src="../media/neurallut/harbor.jpg" width="960">

<img src="../media/neurallut/fox.jpg" width="960">

Original, flattened, graded. Predicting and applying takes **3.7 ms** at 640x640
on a Radeon 8060S (RADV, 2026-09-30). The table matches PyTorch to 3.6e-7 and
the apply matches upstream's `trilinear_kernel.cu` to 3.0e-7
(`tools/verify_neurallut.jl`).

## Assets

One artifact, `neurallut` (2.3 MB), downloaded on first use.
