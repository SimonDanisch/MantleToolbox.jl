# Qwen35Runner

[Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on Mantle: a small chat
model with Q4_K weights, answering greedily in a context of 256 tokens. The
WebGPU demo runs the same weights in the browser. Apache-2.0.

## Use

```julia
using Qwen35Runner

m = Qwen35Runner.model()             # or model(; device = Mantle.Device("radeon"))
reply = m([(role = "user", content = "What causes a rainbow?")], 128)
close(m)
```

| argument | |
|---|---|
| `messages` | the conversation, `(role, content)` pairs with roles `"system"`, `"user"` and `"assistant"` |
| `max_tokens` | 1 to 128, default 128 |

Returns the reply as a `String`. The conversation and the reply have to fit into
256 tokens; a longer conversation throws an `ArgumentError`. A `progress`
keyword receives the reply so far as a `RunnerAPI.PartialText`.

## Assets

One artifact, `qwen35-08b-q4k` (459 MB download): the packed weights, the
tokenizer and the chat template, with the model's `LICENSE`. It downloads on
first use.
