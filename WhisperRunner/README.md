# WhisperRunner

[Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
speech recognition on Lava: a log-mel front end on the device, the encoder, and a
4-layer decoder with a KV cache, inside a port of whisper.cpp's 30 s window loop.
MIT.

## Use

```julia
using WhisperRunner

m = WhisperRunner.model()            # or model(; device = Mantle.Device("radeon"))
text = m(read("talk.mp4"))           # anything ffmpeg opens
text = m(read("talk.mp4"), "de", true)   # German speech, translated to English
close(m)
```

| argument | |
|---|---|
| `audio` | the bytes of an audio or video file |
| `language` | a language code such as `"en"`, or `nothing` (default) to detect it from the first window |
| `translate` | `true` translates to English; default `false` |

Returns the transcript as a `String`.

## Examples

The two lines [KokoroRunner](../KokoroRunner/README.md) speaks, transcribed back:

| audio | transcript |
|---|---|
| [line1.mp3](../media/kokoro/line1.mp3) | The fox in these pictures was never photographed. A diffusion model drew it, and every other model on this page took it from there. |
| [line2.mp3](../media/kokoro/line2.mp3) | Each network runs on the graphics card through Vulkan from one Julia process with no Python anywhere. |

Both word for word what HF transformers returns for the same files. **1.0 s**
and **0.7 s** a file on a Radeon 8060S (RADV, 2026-09-30), ffmpeg decode
included. A 3 s clip costs what a 30 s one does: the encoder's extents are fixed.

## Assets

| artifact | size | |
|---|---|---|
| `whisper` | 1.19 GiB | the fp16 encoder |
| `whisper-decoder` | 386 MiB download | decoder, tokenizer, generation config |
| `whisper-fp32` | 2.37 GiB | the fp32 encoder, for parity checks only |
