# PPDocLayoutRunner

PP-DocLayoutV3 on the GPU: a page's regions, what each is, and the order to
read them in. The 33M-parameter detector from PaddleOCR (an RT-DETR with a
reading-order head) sees the page at 800x800 and reports regions of 25 kinds:
text, document and paragraph titles, tables, images, charts, formulas, headers,
footers, footnotes, seals, page numbers and more.

## Use

```julia
using PPDocLayoutRunner, FileIO

m = PPDocLayoutRunner.model()        # or model(; device = Mantle.Device("radeon"))
for r in m(load("invoice.png"), 0.5)  # in reading order
    println(r.kind, " ", r.score, " ", r.box)
end
close(m)
```

| argument | |
|---|---|
| `image` | the page, any colour image |
| `threshold` | the score a region needs, 0.1 to 0.95, default 0.5 |

Returns the regions in reading order, each a `(kind, score, box)` named tuple:
`kind` a `Symbol` such as `:text` or `:table`, `box` the `(x0, y0, x1, y1)` edges
in page pixels.
Use a model on the thread that made its device: Mantle submits from there.

## Measured

On a Radeon RX 7900 XTX (RADV), 2026-10-15, against PyTorch on the same input
tensor: the same regions kept, class logits within 0.02 and boxes within half
a pixel at 800x800, the same reading order. On a rendered A4 invoice at 300 dpi
the runner finds the same 15 regions as PyTorch's pipeline, kinds and order
included, in 0.11 s including the upload.

## Assets

One artifact, `ppdoclayoutv3`, downloaded on first use. Code and weights:
Apache-2.0, `PaddlePaddle/PP-DocLayoutV3_safetensors` through Hugging Face
Transformers.
