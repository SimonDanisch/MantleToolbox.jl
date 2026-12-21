# Hunyuan3DRunner

[Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)'s shape branch
on Lava: one RGBA cut-out in, a watertight triangle mesh out. **Non-commercial**
(Tencent Hunyuan Non-Commercial License).

## Use

```julia
using Hunyuan3DRunner, FileIO, Random

m = Hunyuan3DRunner.model()          # or model(; device = Mantle.Device("radeon"))
Random.seed!(1)                      # the starting latents come from the global RNG
result = m(load("apple.png"), 30, 192)
close(m)
result.mesh.vertices                 # (3, V) Float32 in [-1.01, 1.01)
result.mesh.faces                    # (3, F) Int32, 1-based, wound outward
```

| argument | |
|---|---|
| `image` | an RGBA cut-out with a real alpha channel |
| `steps` | denoising steps, 10 to 50 in steps of 5, default 30 |
| `resolution` | the extraction grid: 128, 192 (default), 256 or 384 |

There is no background removal here, so bring a cut-out (SAM 2, or Qwen-Image's
own alpha); an opaque picture is all foreground. The mesh comes straight from
the extraction, without decimation; `result.filename` is `hunyuan3d.obj`.

This is the shape only. The texture branch (`hunyuan3d-paintpbr-v2-1`) is not
ported; `tools/project_texture.jl` is the stopgap, projecting the picture the
shape came from back onto it and filling the rest from its edges.

## Examples

The Qwen-Image apple, whose alpha is the model's own, as a mesh, decimated to
40,000 faces, coloured by `tools/project_texture.jl` and path traced with
RayMakie:

<img src="../media/hunyuan3d/apple.jpg" width="960">

The input, the side the picture saw, and two the model invented. **422 s** from
picture to mesh on a Radeon 8060S (RADV, 2026-09-30) at 50 steps and resolution
384, which gave 1,139,056 faces. On an RTX 4000 Ada it measured 188.6 s: 100 s
in the denoiser, 88 s in the geometry decoder.

## Assets

Eight artifacts, 6.9 GB together, all downloaded on first use:

| artifact | size | |
|---|---|---|
| `hunyuan3d` | 0.9 MB | the DiT graph |
| `hunyuan3d-dit-w1` … `-w4` | 5.9 GB | its fp16 weights, in four parts for GitHub's 2 GiB asset limit |
| `hunyuan3d-cond` | 581 MB | the DINOv2 conditioner |
| `hunyuan3d-vae` | 385 MB | the shape VAE |
| `hunyuan3d-geo` | 25 MB | the geometry decoder |
