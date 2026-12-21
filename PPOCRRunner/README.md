# PPOCRRunner

PP-OCRv6 medium on the GPU: the lines of text on a page and what they say. Two
networks from PaddleOCR, through the PyTorch ports in Hugging Face Transformers:

| network | what it does | parameters |
|---|---|---:|
| PP-OCRv6 medium det | marks every pixel inside a line of text (PP-LCNetV4, FPN neck, DB head) | 22M |
| PP-OCRv6 medium rec | reads one line, 48 pixels high (PP-LCNetV4, two SVTR blocks, CTC over 18710 characters) | 19M |

License: **Apache-2.0**, code and weights. Latin script including ä ö ü ß €,
and Chinese, Japanese, Korean and more.

## Use

```julia
using PPOCRRunner, FileIO

m = PPOCRRunner.model()              # or model(; device = Mantle.Device("radeon"))
print(m(load("letter.png")))         # one line of text per line on the page
close(m)
```

| argument | |
|---|---|
| `image` | an upright page, any colour image |

Returns the text as a `String`, its lines in reading order, separated by `\n`.
Use a model on the thread that made its device: Mantle submits from there.

## Measured

On a Radeon RX 7900 XTX (RADV), 2026-10-10, against PyTorch on the same inputs:

| | result |
|---|---|
| detector map, 1280x1792 | within 7.9e-4 of PyTorch, 93 ms |
| recogniser, a batch of two lines | same character at every time step, best probability within 1.2e-4; each line as read alone |
| an A4 letter at 300 dpi | 125 of 125 words, 0.57 s |
| a photographed menu card | 22 of 22 words incl. "HOCHZEITSMENÜ", where Tesseract 5 gets 21 |

Tesseract 5 on the same letter takes 2.0 s on one CPU core. On degraded copies
of the card (half resolution, blur, JPEG at quality 25, a shadow across it)
PP-OCRv6 stayed at 100% and Tesseract fell to 91%, and to 4.5% under the shadow.

## Assets

Three artifacts, `ppocrv6_det`, `ppocrv6_rec` and `ppocr_docori`, downloaded on
first use.
