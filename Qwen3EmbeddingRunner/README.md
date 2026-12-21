# Qwen3EmbeddingRunner

[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) through
DNNKernels and Mantle: normalized 1024-dimensional vectors for retrieval.
Apache-2.0.

## Use

```julia
using Qwen3EmbeddingRunner

m = Qwen3EmbeddingRunner.model()     # or model(; device = Mantle.Device("radeon"))
v = m("Macros for operating on DataFrames")   # Vector{Float32}, unit length
close(m)
```

| argument | |
|---|---|
| `text` | the text to embed |

Two texts are as similar as the dot product of their vectors.

## Assets

The graph, fp16 weights, host embedding table, retrieval instruction and
tokenizer are the lazy `qwen3embedding` artifact, downloaded on first use; its
license and attribution travel with it. The `qwen3embedding-refs` artifact holds
only the fp32 parity-test fixtures.
