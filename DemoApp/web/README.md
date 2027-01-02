# MantleToolbox WebGPU demos

A static page that runs MantleToolbox models and Hikari scenes on the visitor's GPU,
without Julia. Each card is one Mantle graph, written by `Mantle.export!` with the
device memory it starts from. The page loads it with `graph.js`; each
`graph.run(inputs)` runs the whole graph once, and gated regions skip what the
inputs did not change.

| Card | Kind | What a run does |
|---|---|---|
| Hikari | orbit | One path-traced sample per pixel of the studio scene, denoised with OIDN at 4, 16, 64 and 256 samples |
| Breeze · BOMEX clouds | orbit | The same for the BOMEX cloud field (optional data) |
| Maelstrom | orbit | The same for a frame of a Maelstrom.jl whirlpool (optional data) |
| Neural LUT | image | A color grade predicted for the image |
| Depth Anything V2 | image | Relative depth of the image |
| UVDoc | image | The photo of a curved page, straightened |
| Qwen3.5 0.8B | text | Reads the question, then decodes up to 8 tokens per run, greedily, in a context of 256 tokens |
| SAM 2.1 | segment | Encodes the image once; each click decodes the mask of the points (optional data) |
| Bonsai 2 27B | text | Like Qwen3.5, with Prism's ternary 27B model; its 5.8 GB of data files are served from Hugging Face (optional) |

An orbit card moves the camera on the GPU: drag to orbit, right-drag or Shift-drag
to pan, scroll or pinch to zoom, double-click to go back. The text card tokenizes
with Julia's `QwenTokenizers`, compiled to WebAssembly with Whisk (`tokenizer.jl`).

## Build

The build runs each graph in a hidden Electron window, so on Linux it needs a
display. Depth Anything and SAM 2.1 also export a portable bake that uses
`shader-f16` with standard WebGPU compute limits. The page selects the first
bake whose features and limits the visitor's adapter supports.

```sh
julia --project=. DemoApp/web/build.jl [--sam2-export DIR] [--breeze-volume FILE] \
    [--maelstrom-frame DIR --maelstrom-chop FILE] [--bonsai-files URL] OUTPUT [DEMO...]
python3 -m http.server --directory OUTPUT 8000
```

Without `DEMO` names, every available card is built; with them, only those, and
the page lists every card exported to `OUTPUT`. Cards with optional data are
available when it is given:

- `--sam2-export DIR`: SAM 2.1 Tiny at 512 pixels, exported from the MantleToolbox checkout:
  ```sh
  curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o sam2.1_hiera_tiny.pt
  uv run tools/export_sam2.py --size tiny --resolution 512 --exact-points 4 --image-predictor \
    --checkpoint sam2.1_hiera_tiny.pt --out sam2-tiny-web
  ```
- `--breeze-volume FILE`: the BOMEX cloud field as a NanoVDB file, from RayDemo's
  [`Volumes/cloud_bomex.jl`](https://github.com/SimonDanisch/RayDemo/blob/ffd4d1fc99014306138ef3102e307a6329fc69f1/Volumes/cloud_bomex.jl).
- `--maelstrom-frame DIR --maelstrom-chop FILE`: a saved Maelstrom.jl frame (`water`,
  `foam`, `bubbles` and `spray` NanoVDB fields and `ready.json`) and the recipe of
  its small waves (`Chop` and `heights`). The whitewater fields are averaged to 5 cm.
- `--bonsai-files URL`: where the page fetches the Bonsai export's `data/` files from.
  They are too large for Pages, so `pack` leaves them out; upload `OUTPUT/bonsai/data`
  to that URL (it needs CORS and range requests, which Hugging Face serves). The
  published page uses
  `https://huggingface.co/SimSimDanDan/bonsai2-27b-mantletoolbox-web/resolve/main/`.
  Build with `./` to check the card from the local files first.

## Check

```sh
julia --project=. DemoApp/web/test/page.jl OUTPUT [DEMO...]
```

opens the page in a hidden Electron window and runs every card: an image card
once, SAM 2.1 with two clicks, an orbit card after a zoom and a drag, and the
text card on its sample question, whose reply must equal the one Julia gave at
build time.

## Publish

The **WebGPU demo** workflow deploys the page to GitHub Pages on pushes to `main`
that change the demo. CI has no GPU, so the exports are release assets: the
workflow downloads the tarballs listed in `site.sha256` from the `assets-v2`
release, checks them, and writes the page around them with `page.jl`. A change
to the page, the player or the style needs no new assets.

After a new build, pack it and upload the tarballs that changed:

```julia
include("DemoApp/web/build.jl")
WebDemos.pack("OUTPUT", "assets")   # also writes DemoApp/web/site.sha256
```

```sh
gh release upload assets-v2 assets/*.tar --clobber --repo SimonDanisch/MantleToolbox.jl
```

Then push `site.sha256` with the source changes. Pages serves at most 1 GB; the
site is about 820 MB with every card.

## Live GLB uploads

The live viewer accepts self-contained glTF 2.0 binary files up to 32 MiB. It
sends the file to the Julia session, imports the mesh and its materials with
MeshIO and RayMakie, and traces it with WebGPU in the browser. Choose **Stop**
to release the scene and open another file. Unlike the static page, it needs a
Julia session.

```julia
include("DemoApp/web/live_gltf.jl")
LiveGLTF.app()
```

In a Bonito session, return the app as the result. To open it from a Julia REPL,
serve it with `Bonito.Server(LiveGLTF.app(), "127.0.0.1", 8080)`.
