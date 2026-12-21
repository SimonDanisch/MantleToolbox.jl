# UVDocRunner

Straightens curved document images with
[UVDoc](https://github.com/tanguymagne/UVDoc) on the GPU through DNNKernels and
Mantle. The network predicts a backward deformation grid, and the page is
resampled along it at its full resolution. Apache-2.0, code and weights.

## Use

```julia
using UVDocRunner, FileIO

m = UVDocRunner.model()              # or model(; device = Mantle.Device("radeon"))
flat = m(load("page.jpg"))           # RGB{Float32}, the same size as the page
close(m)
```

| argument | |
|---|---|
| `image` | a photographed page, any colour image |

Resizing into the network's 488x712 input, the network and the warp along its
grid all run on the device; only the flattened page comes back. Preprocessing,
grid interpolation and image sampling match Transformers' `UVDocImageProcessor`:
bilinear, `align_corners=true`, zero padding outside the source. UVDoc estimates
geometry; it does not guarantee that an already flat page remains unchanged.
Use a model on the thread that made its device: Mantle submits from there.

## Assets and validation

One artifact, `uvdoc`, downloaded on first use. Model:
[PaddlePaddle/UVDoc_safetensors](https://huggingface.co/PaddlePaddle/UVDoc_safetensors),
the Transformers port of UVDoc. 7.9M parameters, fp32. The first convolution's
channels are reversed so the runner takes RGB; the export is checked against the
unmodified BGR model.

Tests compare the device's preprocessing, the network and the warp with
PyTorch's inputs, predicted grid and full-resolution output separately, plus
identity, reflection and border grids written where the network writes its own.
