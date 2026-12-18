function binary_link(data, mime, filename)
    asset = Bonito.BinaryAsset(data, mime)
    return asset, DOM.a("Download $filename"; href=asset, download=filename, class="mantle-demo-button")
end

function picture(image; filename="image.png", alt="Result")
    io = IOBuffer()
    PNGFiles.save(io, image)
    asset, download = binary_link(take!(io), "image/png", filename)
    return DOM.div(DOM.img(; src=asset, alt), DOM.div(download))
end

output_app(::API.Text, text, inputs) = DOM.pre(String(text))
output_app(port::API.Image, image, inputs) = picture(image; alt=port.label)

function output_app(::API.Mask, mask, inputs)
    image = first(inputs)
    pixels = map(image, mask) do pixel, keep
        keep > 0 || return RGB{Float32}(pixel)
        return RGB{Float32}(0.6f0 * red(pixel) + 0.032f0,
                            0.6f0 * green(pixel) + 0.288f0,
                            0.6f0 * blue(pixel) + 0.212f0)
    end
    return DOM.div(picture(pixels; filename="overlay.png", alt="Segmentation overlay"),
                   picture(Gray.(mask .> 0); filename="mask.png", alt="Binary mask"))
end

function wav_data(samples, rate)
    io = IOBuffer()
    write(io, "RIFF", htol(UInt32(36 + 2length(samples))), "WAVEfmt ",
          htol(UInt32(16)), htol(UInt16(1)), htol(UInt16(1)),
          htol(UInt32(rate)), htol(UInt32(2rate)), htol(UInt16(2)), htol(UInt16(16)),
          "data", htol(UInt32(2length(samples))))
    for sample in samples
        write(io, htol(round(Int16, 32767 * clamp(sample, -1, 1))))
    end
    return take!(io)
end

function output_app(::API.Audio, audio::API.AudioResult, inputs)
    asset, download = binary_link(wav_data(audio.samples, audio.sample_rate), "audio/wav", "speech.wav")
    return DOM.div(DOM.audio(; src=asset, controls=true), DOM.div(download))
end

function read_clip(bytes)
    ffmpeg_jll = Base.require(@__MODULE__, :FFMPEG_jll)
    ffprobe, ffmpeg = Base.invokelatest(() -> (ffmpeg_jll.ffprobe(), ffmpeg_jll.ffmpeg()))
    return mktempdir() do directory
        file = joinpath(directory, "input")
        write(file, bytes)
        metadata = readchomp(`$ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of default=noprint_wrappers=1:nokey=1 $file`)
        fractions = split(metadata, '/')
        fps = parse(Float64, first(fractions)) / (length(fractions) == 2 ? parse(Float64, last(fractions)) : 1)
        isfinite(fps) && fps > 0 || throw(ArgumentError("Could not read the video frame rate"))
        pattern = joinpath(directory, "%06d.png")
        run(`$ffmpeg -v error -i $file -fps_mode passthrough $pattern`)
        frames = [PNGFiles.load(path) for path in sort(readdir(directory; join=true)) if endswith(path, ".png")]
        isempty(frames) && throw(ArgumentError("The video contains no frames"))
        return API.Clip(frames, fps)
    end
end

function output_app(::API.Video, video::API.Clip, inputs)
    ffmpeg_jll = Base.require(@__MODULE__, :FFMPEG_jll)
    ffmpeg = Base.invokelatest(() -> ffmpeg_jll.ffmpeg())
    bytes = mktempdir() do directory
        for (i, frame) in enumerate(video.frames)
            PNGFiles.save(joinpath(directory, lpad(string(i), 6, '0') * ".png"), frame)
        end
        pattern = joinpath(directory, "%06d.png")
        file = joinpath(directory, "result.webm")
        fps = video.fps
        run(`$ffmpeg -v error -framerate $fps -i $pattern -c:v libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0 $file`)
        read(file)
    end
    asset, download = binary_link(bytes, "video/webm", "result.webm")
    return DOM.div(DOM.video(; src=asset, controls=true), DOM.div(download))
end

geometry(mesh::GeometryBasics.AbstractMesh) = mesh

function geometry(shape::NamedTuple)
    points = [Point3f(shape.vertices[:, i]) for i in axes(shape.vertices, 2)]
    faces = [GLTriangleFace(shape.faces[:, i]...) for i in axes(shape.faces, 2)]
    return GeometryBasics.normal_mesh(points, faces)
end

function output_app(::API.Mesh, result::API.MeshResult, inputs)
    fileio = Base.require(@__MODULE__, :FileIO)
    Base.require(@__MODULE__, :MeshIO)
    makie = Base.require(@__MODULE__, :Makie)
    wglmakie = Base.require(@__MODULE__, :WGLMakie)
    return Base.invokelatest(mesh_output, result, fileio, makie, wglmakie)
end

function mesh_output(result::API.MeshResult, fileio, makie, wglmakie)
    mesh = geometry(result.mesh)
    bytes = mktempdir() do directory
        path = joinpath(directory, result.filename)
        fileio.save(path, mesh)
        read(path)
    end
    mime = endswith(result.filename, ".glb") ? "model/gltf-binary" : "text/plain"
    _, download = binary_link(bytes, mime, result.filename)
    wglmakie.activate!()
    fig = makie.Figure(size=(580, 440))
    axis = makie.LScene(fig[1, 1]; show_axis=false)
    makie.mesh!(axis, mesh; color=RGB(0.47, 0.68, 0.63))
    return DOM.div(fig, DOM.div(download))
end

function output_app(::API.Regions, regions, inputs)
    if isempty(regions)
        return DOM.p("No regions found")
    end
    return DOM.table(
        DOM.thead(DOM.tr(DOM.th("Region"), DOM.th("Confidence"), DOM.th("Bounds"))),
        DOM.tbody((DOM.tr(DOM.td(string(r.kind)), DOM.td(string(round(r.score; digits=2))),
                          DOM.td(join(round.(Int, r.box), ", "))) for r in regions)...))
end

function output_app(::API.Embedding, embedding, inputs)
    data = vec(Array(embedding))
    _, download = binary_link(Vector{UInt8}(codeunits(JSON3.write(data))),
                              "application/json", "embedding.json")
    return DOM.div(DOM.p("$(length(data)) dimensions"), download)
end
