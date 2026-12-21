# RIFERunner

[RIFE 4.26](https://github.com/hzwer/Practical-RIFE) frame interpolation on
Lava: the frame at any position between two others. MIT.

## Use

```julia
using RIFERunner, FileIO

m = RIFERunner.model()               # or model(; device = Mantle.Device("radeon"))
middle = m(load("a.png"), load("b.png"), 0.5)
close(m)
```

| argument | |
|---|---|
| `first_frame` | the frame at position 0 |
| `second_frame` | the frame at position 1 |
| `position` | 0 to 1 in steps of 0.05, default 0.5 |

Returns the frame at `position`, at 1920x1152, the export's fixed size: both
frames are resized to it first. For slow motion, call it at 0.25, 0.5 and 0.75.

## Examples

A fast camera push-in, 12% closer and 2 degrees turned between the two frames.
The second row is the mechanic at 1:1.

<img src="../media/rife/pushin.jpg" width="960">

First frame, a cross-fade of the two, RIFE at 0.5, second frame. The cross-fade
shows both frames at once; RIFE moves the picture.

**0.26 s** a frame on a Radeon 8060S (RADV, 2026-09-30), at 1920x1152. The
output matches PyTorch to 3.3e-4 max and 4.9e-7 mean (`tools/verify_rife.jl`).

## Assets

One artifact, `rife` (22 MB), downloaded on first use.
