import DNNKernels: RunnerAPI

struct VoicePresets end

RunnerAPI.choicevalues(::VoicePresets) =
    sort!(DNNKernels.safetensorsnames(joinpath(assetdir(), "voices.safetensors")))

inputs() = (text=RunnerAPI.Optional(RunnerAPI.Text()),
            voice=RunnerAPI.Choice("Voice preset", VoicePresets(), "af_heart"),
            speed=RunnerAPI.Scalar("Speed", 0.5:0.1:2.0; default=1.0),
            phonemes=RunnerAPI.Optional(RunnerAPI.Text("Phonemes")))
outputs() = RunnerAPI.Audio("Speech")
model(; device=RunnerAPI.defaultdevice()) = Kokoro(; backend=device)

function (m::Kokoro)(text, voice="af_heart", speed=1.0, phonemes=nothing; progress=identity)
    isempty(voice) && (voice = "af_heart")
    text === nothing && phonemes === nothing && throw(ArgumentError("Enter text or phonemes"))
    samples = phonemes === nothing ? speak(m, text; voice, speed) : speak(m; phonemes, voice, speed)
    return RunnerAPI.AudioResult(samples, SAMPLERATE)
end

Base.close(m::Kokoro) = close(m.model)
