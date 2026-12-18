import DNNKernels: RunnerAPI

inputs() = (audio=RunnerAPI.Audio(), language=RunnerAPI.Optional(RunnerAPI.Text("Language code")),
            translate=RunnerAPI.Toggle("Translate to English"))
outputs() = RunnerAPI.Text("Transcript")
model(; device=RunnerAPI.defaultdevice()) = whisper(; backend=device)

function (m::Whisper)(audio::AbstractVector{UInt8}, language=nothing, translate=false; progress=identity)
    return mktemp() do path, io
        write(io, audio)
        flush(io)
        first(transcribe(m, path; language, task=translate ? :translate : :transcribe))
    end
end

function Base.close(m::Whisper)
    close(m.encoder)
    close(m.decoder)
    c = m.cache
    foreach(KA.unsafe_free!, (c.self_k, c.self_v, c.cross_k, c.cross_v, m.ids, m.pos))
    return nothing
end
