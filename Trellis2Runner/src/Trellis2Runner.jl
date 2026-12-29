"""
TRELLIS.2 image-to-3D on Lava.

`Trellis2ImageTo3DPipeline.run` with `pipeline_type` 512 or 1024_cascade:
DINOv3 conditions a dense flow over a 16^3 latent, whose decoded occupancy gives
the voxels; SLat flow models sample a shape latent and a texture latent on those
voxels, and two sparse decoders turn them into a mesh with PBR attributes.

The flow models and the conditioner are graphs exported by
`tools/export_trellis2.py`, each with its `sampling.json`, and published with
their weights as artifacts (see `assets.jl`); the sampler, the voxel
bookkeeping, the sparse decoders and the mesh post-processing are written here.
"""
module Trellis2Runner

using Lava, DNNKernels
import Mantle
using GPUMeshing: GPUMeshing, runonce!, prefixsum, lastentry, select, compactcolumns, compactcols!, vertex,
                  SparseGrid, voxelcorners, edgequads, dualcontour
import JSON3
import KernelInterface as KI
import AcceleratedKernels as AK
import Atomix
import Random
import DataStructures
import SparseArrays
using LazyArtifacts
using Artifacts: artifact_hash, artifact_exists
using GeometryBasics: GeometryBasics, Point3f, Vec, Vec2f, Vec3, Vec3f, GLTriangleFace
using ColorTypes: RGB, RGBA, N0f8
using LinearAlgebra: cross, dot, norm, normalize
using DNNKernels: loadgraph, readsafetensors, Model, call, linspace, emitgraph!


include("sampler.jl")
include("structure.jl")
include("assets.jl")
include("pipeline.jl")
include("decoder.jl")
include("decodergraph.jl")
include("topology.jl")
include("mesh.jl")
include("image.jl")
include("simplify.jl")
include("cleanup.jl")
include("lscm.jl")
include("piecewise.jl")
include("pack.jl")
include("surface.jl")
include("remesh.jl")
include("texture.jl")
include("generate.jl")

include("demo.jl")

# Compile the host paths on an installed backend's types. Package precompilation
# needs neither a GPU context nor the TRELLIS.2 artifacts.
Mantle.@setup_workload begin
    rgba = fill(UInt8(255), 4, 20, 32)
    Mantle.@compile_workload begin
        dinoinput(rgba; size = 16)
        for D in Mantle.precompile_device_types()
            Base.precompile(GPUMeshing.runonce!, (Mantle.Graph{D},))
            Base.precompile(DNNKernels.planfor,
                (D, DNNKernels.Graph, Dict{String,Any}, NamedTuple{()}))
            Base.precompile(Tuple{typeof(Core.kwcall),NamedTuple{(:backend,:cascade),Tuple{D,Bool}},
                                  Type{Trellis2}})
        end
    end
end

end # module
