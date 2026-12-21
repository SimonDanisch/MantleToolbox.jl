# BonsaiRunner

Prism's [Ternary Bonsai 2 27B PTQ1 GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
on Mantle: a text-only chat model. The checkpoint stays in its 1.58-bit PTQ1
representation on the GPU; it is not expanded into a dense 27B matrix set.

## Use

```julia
using BonsaiRunner

m = BonsaiRunner.model()             # or model(; device = Mantle.Device("radeon"))
reply = m([(role = "user", content = "Explain Vulkan barriers.")], 256)
close(m)
```

| argument | |
|---|---|
| `messages` | the conversation, `(role, content)` pairs with roles `"system"`, `"user"` and `"assistant"` |
| `max_tokens` | 16 to 1024 in steps of 16, default 128 |
| `thinking` | `true` lets the model think before it replies; default `false` |

Returns the reply as a `String`. Decoding is greedy. Each call reads the whole
conversation from the start, which with the reply has to fit into 4,096 tokens.
A `progress` keyword receives the reply so far as a `RunnerAPI.PartialText`.

## Example

`thinking = false`:

> **In three sentences: why does a Vulkan compute shader need a pipeline barrier
> between two dispatches that share a buffer?**
>
> Vulkan requires explicit synchronization because the driver does not guarantee
> that the results of a previous compute dispatch are visible to subsequent
> commands until a barrier is issued. Without a pipeline barrier, the second
> dispatch may begin executing before the first has finished writing to the
> shared buffer, leading to undefined behavior or data races. The barrier ensures
> that all previous writes to the buffer are complete and visible before the next
> dispatch reads from or writes to it.

86 tokens at **29.3 tokens/s**, after a 35-token prompt at 29.2 tokens/s (to
the first token), on a Radeon 8060S (RADV, 2026-10-10). An M5 (Metal) answers in
90 tokens, its last sentence worded differently, at 14.3 tokens/s after the
prompt at 22.0 tokens/s; it throttles within seconds, and cool it decodes at
about 17 tokens/s.

## Assets

The official PTQ1 GGUF comes from four lazy artifacts on MantleToolbox's
`assets-v1` release; the 5.95 GB checkpoint exceeds GitHub's 2 GiB per-asset
limit. On first use BonsaiRunner downloads and verifies each part, assembles the
original GGUF in its Scratch.jl cache and verifies the upstream SHA-256. Allow
about 12 GB of local storage for the parts plus the assembled file.

The 4,096-token context holds K and V as symmetric Q8, 33,280 bytes per token
across the 16 attention layers (about 130 MiB), plus about 144 MiB of recurrent
state.

## Local API and OpenCode

The [Mantle chat server](../tools/mantle_chat.md) also supports Qwen4 and
local Julia adapters. From the workspace containing BonsaiRunner and JSON3:

```sh
python3 dev/MantleToolbox.jl/tools/bonsai_server.py --project "$PWD"
```

The server reuses the artifact checkpoint, loads it once, warms the GPU paths,
then reports readiness at `http://127.0.0.1:8092/health`. It exposes
`GET /v1/models` and streaming/non-streaming `POST /v1/chat/completions` with
model ID `bonsai-27b`. Requests run one at a time with two resident conversation
slots. Exact token prefixes reuse their KV and recurrent state; edited, shortened
or unrelated histories reset recurrence while retaining compiled plans. Usage
reports `prompt_tokens_details.cached_tokens`, and non-streaming replies include
separate prefill/decode timings. `cache_prompt: false` forces a fresh-state
comparison. By default requests have thinking disabled, a 16,384-token combined
context limit and up to 4,096 output tokens. The server uses greedy generation
with text input and function tools. The stdlib Python HTTP frontend drives a
resident Julia worker; no additional Python packages are needed. Keep the
listener local; it is not an authenticated public service.

Add a separate provider to OpenCode's existing configuration:

```json
{
  "provider": {
    "bonsai-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "BonsaiRunner (local)",
      "options": {"baseURL": "http://127.0.0.1:8092/v1", "apiKey": "local"},
      "models": {
        "bonsai-27b": {
          "name": "Bonsai 27B (local)",
          "tool_call": true,
          "reasoning": false,
          "limit": {"context": 16384, "output": 4096}
        }
      }
    }
  }
}
```

Select `bonsai-local/bonsai-27b` in OpenCode. OpenCode executes tools under the
agent's permissions and sends their results back to the model.
A caller such as BonitoAgents continues to use OpenCode's provider configuration.
