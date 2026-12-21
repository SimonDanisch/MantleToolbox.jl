# IdeogramRunner

Ideogram 4.6 Dev NF4 on Mantle, from the original packed checkpoint: 512x512
text to image and editing with up to two reference images. **Non-commercial**
([Ideogram model agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)).

## Use

```julia
using IdeogramRunner, FileIO, Random

m = IdeogramRunner.model()           # or model(; device = Mantle.Device("RTX 4000 Ada"))
Random.seed!(46)                     # the seed comes from the global RNG
fox = m("A ceramic fox on a blue pedestal")
edit = m("Make the pedestal red", [fox])
save("fox.png", fox)
close(m)
```

| argument | |
|---|---|
| `prompt` | up to 256 tokens, chat formatting included |
| `references` | 0 to 2 images to edit or combine |

Returns a 512x512 RGB image. A reference is scaled to fit 512x512 and centred on
a white canvas whose sides are multiples of 32, at least 256. The model keeps
its weights and plans on the device between calls.

## Assets

The tokenizer and the original NF4 checkpoint tensors from Ideogram's
[December 2026 release](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4/tree/9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf),
about 10 GB, download on first use. Each archive includes the model agreement
and the attribution notice.
