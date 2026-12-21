# BasicVSRRunner

[BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus) (REDS4) on Lava:
4x upscaling of a clip, each frame aligned against its neighbours through
optical flow and deformable convolution. Apache-2.0.

## Use

```julia
using BasicVSRRunner
using BasicVSRRunner: RunnerAPI

m = BasicVSRRunner.model()            # or model(; device = Mantle.Device("radeon"))
clip = RunnerAPI.Clip(frames, 24.0)   # frames: (height, width) colour matrices
hr = m(clip)                          # a Clip of 256x256 frames at the same fps
close(m)
```

| argument | |
|---|---|
| `clip` | the frames and their frame rate |

The network is static: it reads five 64x64 frames at a time. Every frame is
brought to 64x64 by picking pixels, then upscaled to 256x256, five at a time.

**The degradation matters.** REDS4's low-resolution frames are MATLAB
`imresize(x, 1/4, 'bicubic')`, and that is what the model learned to invert.
Pass 64x64 frames reduced that way. Frames reduced another way, or larger frames
the runner has to subsample, come back with ringing and vertical streaks. The
output is not clamped; the model overshoots edges slightly.

## Examples

Five 256x256 windows of the fox, 3 px apart, reduced to 64x64 with a bicubic
filter that matches the training data, and upscaled back:

<img src="../media/basicvsr/fox.jpg" width="1024">

The middle frame at 64x64 (shown with nearest neighbour), bicubic, BasicVSR++,
and the original. **138 ms** for the five frames on a Radeon 8060S (RADV,
2026-09-30).

The output matches upstream's model files, run with the same weights, to 1.1e-5
(max abs over all five 256x256 frames of that clip); `test/runtests.jl` pins it
on a synthetic clip against values written by `tools/verify_basicvsrpp.py`.

## Assets

One artifact, `basicvsrpp` (26 MB, fp32), downloaded on first use.
