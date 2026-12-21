# DepthAnythingRunner

[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) Small
(25M parameters) on Lava: monocular depth from one picture. Apache-2.0, which
only the Small checkpoint is; Base and Large are CC-BY-NC-4.0.

## Use

```julia
using DepthAnythingRunner, FileIO

m = DepthAnythingRunner.model()      # or model(; device = Mantle.Device("radeon"))
depth = m(load("harbor.jpg"))        # 518x518 Gray image
close(m)
```

| argument | |
|---|---|
| `image` | any colour image |

The frame is squashed to 518x518 (not letterboxed) and ImageNet-normalized on the
device. The result is **inverse relative depth**: larger is nearer, with no
metric scale. Each call stretches its own range to [0, 1], so two results are
not on the same scale. It stays at 518x518; resample it to the frame yourself.

## Examples

In the colour map upstream's demo uses (Spectral reversed: red is near).

<img src="../media/depthanything/harbor.jpg" width="640">

<img src="../media/depthanything/fox.jpg" width="640">

**19 to 23 ms** a frame on a Radeon 8060S (RADV, 2026-09-30), upload and resize
included. The map matches PyTorch to 4.2e-5 (`tools/verify_depthanything.jl`).

## Assets

One artifact, `depthanything` (95 MB): the graph and the weights, downloaded on
first use.
