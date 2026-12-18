import DNNKernels: RunnerAPI

inputs() = (messages=RunnerAPI.Chat(), max_tokens=RunnerAPI.Scalar("Max new tokens", 16:16:1024; default=128),
            thinking=RunnerAPI.Toggle("Think before replying"))
outputs() = RunnerAPI.Text("Reply")

struct BonsaiChat{S}
    session::S
end

function model(; device=RunnerAPI.defaultdevice())
    network = Bonsai2(; device, context=4096)
    try
        return BonsaiChat(session(network))
    catch
        close(network)
        rethrow()
    end
end

function (m::BonsaiChat)(messages, max_tokens=128, thinking=false; progress=identity)
    s = m.session
    prompt = chatprompt(messages; thinking)
    # The demo sends the complete conversation on every submit. Reuse the
    # allocation and plans, then ingest that conversation from position zero.
    for pair in values(s.recurrent), array in pair
        fill!(array, 0)
    end
    s.position = 0
    tokenizer = s.model.tokenizer
    generated = generate(s, encode(tokenizer, prompt); max_tokens, on_token=tokens -> begin
        length(tokens) % 4 == 0 && progress(RunnerAPI.PartialText(decode(tokenizer, tokens)))
    end)
    return decode(tokenizer, generated)
end

function Base.close(m::BonsaiChat)
    try
        close(m.session)
    finally
        close(m.session.model)
    end
    return nothing
end
