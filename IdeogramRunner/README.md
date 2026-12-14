# IdeogramRunner

Run Ideogram 4.6 Dev NF4 through Mantle using the original packed checkpoint.
Each `Resident512` instance keeps its weights and inference plans on the
selected device for repeated 512×512 requests. Prompts can use up to 256
tokens including chat formatting. Each request accepts up to two reference
images.

## Checkpoint

`Resident512(device)` downloads the checkpoint on first use through Julia's
artifact system. The artifacts contain the tokenizer and the original NF4
checkpoint tensors from Ideogram's [December 2026 release](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4/tree/9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf).
Pass `Resident512(device, snapshot)` to use an existing Ideogram snapshot.

```julia
using IdeogramRunner, Mantle, PNGFiles

runner = Resident512(Mantle.Device("RTX 4000 Ada"))
pixels = generate(runner, "A ceramic fox on a blue pedestal"; seed=46)
PNGFiles.save("fox.png", pixels)
```

For editing, pass an array or tuple of reference images as the third
argument to `generate`. Reference dimensions must be multiples of 32
between 256 and 512 pixels.

The weights are governed by the [Ideogram model agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
Each archive includes the agreement and attribution notice.

## Tests

Toolbox CI loads the published tokenizer artifact and checks packed NF4
decoding and two-reference token packing on lavapipe. To test the full
checkpoint, run `test/runtests.jl` with `--model-smoke` on a device with
cooperative matrix support and enough memory to run the model.
