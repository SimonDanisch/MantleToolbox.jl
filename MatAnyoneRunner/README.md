# MatAnyoneRunner

[MatAnyone2](https://github.com/pq-yang/MatAnyone) video matting on Lava: given a
mask of the subject on the first frame, a soft alpha matte for every frame. It
carries a mask through a clip; finding the subject is SAM 2's job.
**Non-commercial** (S-Lab License 1.0).

## Use

```julia
using MatAnyoneRunner, SAM2Runner, ColorTypes
using MatAnyoneRunner: RunnerAPI

# frames: a Vector of (height, width) colour matrices
sam = SAM2Runner.model()
mask = sam(frames[1], [(row = 0.7, column = 0.68, include = true)])
close(sam)

m = MatAnyoneRunner.model()          # or model(; device = Mantle.Device("radeon"))
matted = m(RunnerAPI.Clip(frames, 24.0), Gray.(mask ./ 255))
close(m)
```

| argument | |
|---|---|
| `clip` | the frames, `(height, width)` colour matrices, and their frame rate |
| `seed` | the subject on the first frame: an image, white where the subject is |

Returns a `Clip` of RGBA frames: each frame's colour with the matte as its alpha.
The mask is resized to the frames, and anything brighter than half counts as the
subject. Sizes are padded to multiples of 16 internally.

## Examples

SAM 2 marks the mechanic in the first frame of a push-in, 30% closer and 4
degrees turned by the end, and MatAnyone carries him through the other 23:

<img src="../media/matanyone/pushin.jpg" width="960">

Frames 1, 12 and 24, and their mattes. **113 ms** a frame at 640x368 on a
Radeon 8060S (RADV, 2026-09-30).

## Assets

| artifact | size | |
|---|---|---|
| `matanyone` | 136 MB | graphs and weights |
| `matanyone-refs` | 1.2 GB | PyTorch activations for the parity test only |
