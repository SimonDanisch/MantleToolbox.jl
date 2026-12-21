# HorizonRunner

[K2 Horizon 32B](https://huggingface.co/IFM/K2-Horizon-32B) (IFM / MBZUAI), a
dense grouped-query decoder, on Lava: greedy chat with llama.cpp's Q4_K_M
weights (18.9 GiB on the device instead of 65). Apache-2.0.

## Use

```julia
using HorizonRunner

m = HorizonRunner.model()            # or model(; device = Mantle.Device("radeon"))
reply = m([(role = "user", content = "Explain in two sentences what a KV cache is for.")], 256, "low")
close(m)
```

| argument | |
|---|---|
| `messages` | the conversation, `(role, content)` pairs with roles `"system"`, `"user"` and `"assistant"` |
| `max_tokens` | 16 to 1024 in steps of 16, default 128 |
| `effort` | `"low"`, `"medium"` (default) or `"high"`: how long the model reasons before it answers |

Returns the reply as a `String`, the model's reasoning included. The
conversation and the reply have to fit into 4,096 tokens. The tokenizer is
Julia; no Python is needed.

## Speed

Measured on a Radeon 8060S (RADV, 2026-10-13), 128 tokens after a 21-token
prompt: **108.7 ms a token**, at a perplexity of 4.42 over a 261-token English
passage. Prompts of 32, 128, 512 and 2048 tokens take 0.35, 0.71, 2.64 and
12.9 s. Decode alone is level with llama.cpp.

## Assets

Graphs, tokenizer and fp16 weights are lazy artifacts, downloaded on first use
and shared across environments. The weights occupy 64.78 GiB on disk, and every
load reads them and quantizes them to Q4_K_M: 30 s when they are in the page
cache, 60 to 80 s when they are not. They are mapped from their artifact shards
directly, without assembling another checkpoint on disk.
