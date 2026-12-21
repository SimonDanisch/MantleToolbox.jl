# OIDNRunner

Native Mantle inference for Intel Open Image Denoise **v2.5.1**: an independent
Apache-2.0 port using the official, unmodified weights. There is no OIDN C/C++
library in the inference path; the released CPU library is used only to generate
test references.

It runs the high-quality large HDR network and **both auxiliary prefilters**,
albedo and normals. HDR auto-scaling, perceptual transfer functions, 16-pixel
alignment, padding and overlapping tiles follow upstream. On matrix-capable GPUs
it uses Float16 tensors and weights with Float32 matrix accumulation, matching
upstream HIP's precision policy; other devices use Float32. This is spatial, not
temporal, denoising.

## Use

```julia
using OIDNRunner, FileIO

m = OIDNRunner.model()               # or model(; device = Mantle.Device("radeon"))
clean = m(load("noisy.png"), load("albedo.png"), load("normal.png"))
close(m)
```

| argument | |
|---|---|
| `image` | the noisy render, linear RGB; Float32 values above one are kept |
| `albedo` | the albedo guide |
| `normal` | the normal guide, encoded as a colour: `2c - 1` is the normal |
| `clean_aux` | `true` when the guides are already noise-free, which skips their prefilters; default `false` |

Returns an RGB image, clamped to [0, 1] at 8 bits.

## Accuracy and speed

The independent references in `test/references/` are checked in with their
upstream revisions and SHA-256 hashes in `provenance.json`; the network
references come from PyTorch, the pipeline references from the released OIDN
v2.5.1 library. At Float32 on a Radeon 8060S, all three networks match PyTorch
within **1.4e-6** maximum absolute error, and the prefiltered HDR pipeline
matches released OIDN within **1.5e-6 relative RMS** (**1.9e-6** with
overlapping tiles). The Float16 path is within 0.12 to 0.14% relative RMS of
both fixtures. These are reproducible fixtures, not a guarantee on arbitrary
images.

The full pipeline on a 1920x1080 HDR frame with both prefilters, warm and
including host transfers, on a Radeon 8060S:

| | median |
| --- | ---: |
| OIDNRunner, Vulkan | **0.178 s** |
| OIDNRunner, ROCm | **0.146 s** |
| released OIDN 2.5.1 HIP, same GPU | 0.163 s |

The ROCm backend is used when AMDGPU is loaded, Vulkan otherwise. The 1080p
output differs from upstream's fp32 CPU result by 0.142% relative RMS, closer
than upstream HIP itself is (0.186%). Other GPUs have not been tuned and need
their own kernel-tiling sweep.

## Assets

One artifact, `oidn` (45 MB): the albedo, normal and HDR networks with the
official weights, their provenance, `LICENSE` and `NOTICE`. It downloads on
first use.
