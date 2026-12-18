import DNNKernels: RunnerAPI

inputs() = (image=RunnerAPI.Image("Document"),)
outputs() = RunnerAPI.Text("Transcribed text")
model(; device=RunnerAPI.defaultdevice()) = ppocr(; backend=device)
(m::PPOCR)(image; progress=identity) = join((line.text for line in read_lines(m, permutedims(image))), '\n')
