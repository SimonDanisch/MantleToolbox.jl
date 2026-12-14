using Pkg.Artifacts, SHA
include(joinpath(@__DIR__, "shard_safetensors.jl"))

"""Pack the original Ideogram 4.6 Dev NF4 weights as GitHub release artifacts."""
function pack_ideogram(snapshot::AbstractString, archives::AbstractString; tag="assets-v1")
    pkg = joinpath(@__DIR__, "..", "IdeogramRunner")
    toml = joinpath(pkg, "Artifacts.toml")
    license_path = joinpath(snapshot, "model_licenses", "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL")
    license = read(license_path, String)
    attribution = match(r"“(Ideogram 4\.6 is provided under.*?Copyright © Ideogram, Inc\.)”"s, license)
    attribution === nothing && error("Could not locate the attribution in the Ideogram agreement")
    mkpath(archives)
    packed = []

    function finish(populate, name; resharded=false)
        hash = create_artifact() do dir
            populate(dir)
            cp(license_path, joinpath(dir, "LICENSE"); follow_symlinks=true)
            notice = attribution.captures[1] * "\n"
            if resharded
                notice *= "\nMantleToolbox modified the safetensors file layout by sharding the " *
                          "original checkpoint. The tensor values, shapes, and types are unchanged.\n"
            end
            write(joinpath(dir, "Notice"), notice)
        end
        tarball = joinpath(archives, "$name.tar.gz")
        pending = tarball * ".partial"
        if Sys.which("pigz") === nothing
            archive_artifact(hash, pending)
        else
            run(`tar -I 'pigz -1 -p 6' -cf $pending -C $(artifact_path(hash)) .`)
        end
        filesize(pending) < 2^31 || error("Release asset exceeds 2 GiB: $name")
        digest = bytes2hex(open(sha256, pending))
        mv(pending, tarball; force=true)
        url = "https://github.com/SimonDanisch/MantleToolbox.jl/releases/download/$tag/$name.tar.gz"
        push!(packed, (; name, hash, digest, url))
        println(name, " ", hash, " ", round(filesize(tarball) / 2^20; digits=1), " MiB")
        flush(stdout)
    end

    finish("ideogram46-nf4") do dir
        mkpath(joinpath(dir, "tokenizer"))
        cp(joinpath(snapshot, "tokenizer", "tokenizer.json"),
           joinpath(dir, "tokenizer", "tokenizer.json"); follow_symlinks=true)
        cp(joinpath(snapshot, "vae", "diffusion_pytorch_model.safetensors"),
           joinpath(dir, "vae.safetensors"); follow_symlinks=true)
    end

    mktempdir(archives) do staging
        for (component, stem, label) in (("text_encoder", "model", "text"),
                                         ("transformer", "diffusion_pytorch_model", "dit"))
            first = joinpath(snapshot, component, "$stem-00001-of-00002.safetensors")
            second = joinpath(snapshot, component, "$stem-00002-of-00002.safetensors")
            parts = shard(first, staging, 3; stem=label)
            length(parts) == 3 || error("Expected three shards for $first")
            for (i, path) in enumerate([parts; second])
                finish("ideogram46-nf4-$label-$i"; resharded=i <= 3) do dir
                    cp(path, joinpath(dir, "weights.safetensors"); follow_symlinks=true)
                end
            end
        end
    end

    for (; name, hash, digest, url) in packed
        bind_artifact!(toml, name, hash; lazy=true, force=true, download_info=[(url, digest)])
    end
    return [joinpath(archives, item.name * ".tar.gz") for item in packed]
end
