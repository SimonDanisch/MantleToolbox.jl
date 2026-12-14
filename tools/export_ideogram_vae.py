"""Export an Ideogram VAE graph, with weights read from the original shard at runtime."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("upstream", type=Path, help="directory containing ideogram4/autoencoder.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=512, help="output side length for the decoder")
    parser.add_argument("--encoder", action="store_true", help="export the reference-image encoder")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream))
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, _rewrite_diffusers_key
    from ideogram4.latent_norm import LATENT_SCALE, LATENT_SHIFT
    import export_graphs

    side = "encoder" if args.encoder else "decoder"
    if args.encoder:
        # The example must be inside the dynamic range.
        channels, size = 3, 384
        specs = ({2: "h", 3: "w"},)
        dims = {axis: 32 * torch.export.Dim(axis, min=8, max=16) for axis in ("h", "w")}
        dynamic = tuple({index: dims[axis] for index, axis in spec.items()} for spec in specs)
    else:
        channels, size = 32, args.size // 8
        specs = ({},)
        dynamic = None
    with torch.device("meta"):
        model = getattr(AutoEncoder(AutoEncoderParams()), side).half().eval()
        inputs = torch.zeros(1, channels, size, size, dtype=torch.float16)
    with torch.no_grad():
        exported = torch.export.export(model, (inputs,), dynamic_shapes=dynamic, strict=False)
        exported = exported.run_decompositions()
    graph = export_graphs.convert(exported, specs, f"ideogram_{side}")
    assert not export_graphs.save_constants(exported), "Unexpected VAE constants"
    weights = {}
    with safe_open(args.snapshot / "vae/diffusion_pytorch_model.safetensors", framework="pt") as shard:
        for key in shard.keys():
            native = _rewrite_diffusers_key(key)
            if native and native.startswith(side + "."):
                weights[native.removeprefix(side + ".")] = key
    assert set(model.state_dict()) == set(weights)
    graph.update(weights=weights, latent_scale=LATENT_SCALE, latent_shift=LATENT_SHIFT)
    args.output.write_text(json.dumps(graph))


if __name__ == "__main__":
    main()
