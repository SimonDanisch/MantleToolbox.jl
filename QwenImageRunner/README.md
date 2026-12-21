# QwenImageRunner

[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) on Lava, from the
compact [Comfy-Org checkpoints](https://huggingface.co/Comfy-Org/Qwen-Image-2.1):
text to image with a real alpha channel, and edits, composites and cut-outs from
up to twelve reference images. **Non-commercial** (Qwen Research License
Agreement).

## Use

```julia
using QwenImageRunner, FileIO

m = QwenImageRunner.model()          # or model(; device = Mantle.Device("radeon"))
fox = m("a red fox sitting in a snowy forest at sunrise, photorealistic", [], 1024)
apple = m("A glossy red apple, isolated on a transparent background.", [], 1024)
cut = m("This is an RGBA image with transparency. Extract the fox from the picture, " *
        "exactly as it is. The image has alpha channel and the background is transparent.",
        [load("fox.jpg")], 768, 20, 1024)
save("apple.png", apple)
close(m)
```

| argument | |
|---|---|
| `prompt` | up to 1024 tokens |
| `references` | 0 to 12 images to edit, combine or cut out |
| `size` | 256, 512 (default), 768 or 1024: the side of the square output |
| `steps` | denoising steps, 4 to 50 in steps of 2, default 20 |
| `reference_size` | 512 (default), 768 or 1024: each reference is resized to about this squared, at its own aspect ratio |

The seed is fixed, so the same arguments give the same picture. There is no
classifier-free guidance; the checkpoint is meant to be sampled without.

**The image comes back as RGBA, and the alpha is real.** The decoder's fourth
channel is a soft matte: ask for a transparent background in the prompt, or for
a subject extracted from a reference, and the model cuts it out itself. Keep the
alpha when saving; the colour under a transparent pixel is arbitrary, often
purple blotches.

For a cut-out, choose a `size` that differs from `reference_size`. When the
output has exactly the reference's latent grid, the checkpoint tends to return
an over-sharpened copy of the whole picture instead; the Float32 Diffusers
transformer does the same on the same inputs.

## Examples

<table>
<tr>
<td><img src="../media/qwenimage/fox.jpg" width="320"></td>
<td><img src="../media/qwenimage/apple.jpg" width="320"></td>
</tr>
<tr>
<td><em>a red fox sitting in a snowy forest at sunrise, photorealistic</em><br>1024x1024</td>
<td><em>A glossy red apple, isolated on a transparent background.</em><br>1024x1024, RGBA, shown over a checkerboard</td>
</tr>
<tr>
<td><img src="../media/qwenimage/fox_cutout.jpg" width="320"></td>
<td><img src="../media/qwenimage/fox_harbor.jpg" width="480"></td>
</tr>
<tr>
<td><em>The fox extracted</em><br>RGBA, shown over a checkerboard</td>
<td><em>The fox put into a harbor scene</em>, from two references</td>
</tr>
</table>

A 1024x1024 image at 20 steps takes **239 s** on a Radeon 8060S (Vulkan,
2026-09-27), prompt to pixels: 61 s encoding the prompt, 44 s building the
denoiser, 90 s for the steps and 40 s decoding. The encoder (6.9 GB) and the
denoiser (7.26 GB) do not fit on the device at once, so they run one after the
other, each released before the next is built.

**What is checked** (`test/test_condition.jl`, `test/test_transparency.jl`,
fixtures in `qwenimage21-refs`): the reference images' resize and white
composite to the byte, the processor's tokens and patch order and the rotary
positions against the reference code; the vision tower and the VAE encoder
against PyTorch on the real weights; and the VAE decode against Diffusers at
fp32, to a mean alpha error of 1.4e-6, on a real transparent-background
generation.

## Assets

Every weight and graph downloads on first use:

| artifact | size | holds |
| --- | ---: | --- |
| `qwenimage21` | 17 MB | every graph (text to image and reference images), their lifted constants, the tokenizer tables |
| `qwenimage21-vae` | 1.35 GB | VAE decoder graph and fp32 weights |
| `qwenimage21-dit-w1..w6` | 6.8 GB | the INT8 ConvRot denoiser checkpoint |
| `qwenimage21-enc-w1..w5` | 5.9 GB | the W4A8 Qwen3-VL conditioner checkpoint |
| `qwenimage21-refs` | 19 MB | test fixtures only |

The two compact checkpoints are 7.26 GB and 6.31 GB, over GitHub's 2 GiB asset
limit, so they are split byte for byte and merged back on load.

## Licence

The weights are **not** ours to relicense. Qwen-Image 2.1 is released under the
Qwen Research License Agreement, which permits redistribution (section 3) on
three conditions: every recipient gets a copy of the Agreement, modified files
say they were modified, and the attribution notice from 3(c) travels with them.
Every artifact above therefore carries `LICENSE` and `NOTICE`; the `NOTICE`
also lists what was changed and how.

Two terms bind anyone who downloads them. Section 2(b) grants a
**non-commercial** licence only, for research and academic use; commercial use
needs a separate licence from Hangzhou Tongyi Laboratory. Section 4(c) forbids
using "Qwen" as the primary name or identifier of a derivative work, while
allowing descriptive use.
