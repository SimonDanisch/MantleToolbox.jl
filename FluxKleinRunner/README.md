# FluxKleinRunner

[FLUX.2-klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) on
Mantle: text to image and editing with up to two reference images, in four
denoising steps, from packed INT8 weights. Apache-2.0.

## Use

```julia
using FluxKleinRunner, FileIO

m = FluxKleinRunner.model()          # or model(; device = Mantle.Device("radeon"))
fox = m("A red fox in a snowy forest", [], 512)
beach = m("Change the background to a sunny beach", [fox], 512)
save("beach.png", beach)
close(m)
```

| argument | |
|---|---|
| `prompt` | up to 512 tokens |
| `references` | 0 to 2 images to edit or combine |
| `size` | 256, 512 (default), 768 or 1024: the side of the square output |

Returns an RGB image. The seed is fixed, so the same arguments give the same
picture.

## Assets

The INT8 artifacts hold the packed encoder and denoiser matrices, the other
weights, the VAE, the tokenizer and the prepared graphs. They download on first
use from [Hugging Face](https://huggingface.co/SimSimDanDan/flux2-klein-4b-int8-mantletoolbox);
the WebGPU demo uses the same archives. Maintainers build them with
`tools/pack_fluxklein.jl`.
