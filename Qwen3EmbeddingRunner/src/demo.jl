import DNNKernels: RunnerAPI

inputs() = (text=RunnerAPI.Text(),)
outputs() = RunnerAPI.Embedding()
model(; device=RunnerAPI.defaultdevice()) = qwen3embedding(; backend=device)
(m::Qwen3Embedding)(text::AbstractString; progress=identity) = embed(m, text)
Base.close(m::Qwen3Embedding) = close(m.model)
