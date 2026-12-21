# Trellis2Runner

[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) image to textured 3D on
Mantle, the 512 pipeline: DINOv3 conditioning, a dense flow over a 16³ latent
decoded to 64³ occupancy, sparse shape and texture flows, two sparse decoders,
then cumesh's mesh post-processing (dual grid, hole filling, narrow-band remesh,
simplify), UV charting and a PBR texture bake.

## Use

```julia
using Trellis2Runner, FileIO

m = Trellis2Runner.model()           # or model(; device = Mantle.Device("radeon"))
result = m(load("apple.png"), 1024)
save("apple.glb", result.mesh)       # with MeshIO loaded
close(m)
```

| argument | |
|---|---|
| `image` | an RGBA cut-out with a real alpha channel |
| `texture` | the side of the texture: 512, 1024 (default) or 2048 |

Returns `result.mesh`, a GeometryBasics mesh with one PBR material (base colour
and metallic-roughness), simplified to at most 500,000 faces, and
`result.filename`, `trellis2.glb`. The noise is seeded, so the same picture
gives the same mesh. Each call loads the pipeline and frees it again when it
is done.

## Assets

The graphs and weights download on first use, only the components the 512
pipeline uses.
