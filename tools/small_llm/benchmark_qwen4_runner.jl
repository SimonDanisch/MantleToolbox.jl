module Qwen4RunnerBenchmark

import Mantle
include("qwen4.jl")

"""
    run(paths, prompt, placement...; capacity=length(prompt)+129, tokens=128,
        prefill_chunk=64, warmup=0, lookahead=false)

Measure the real Qwen4 checkpoint. Pass zero-based token IDs, and a Mantle
device or a sequence of device-to-layer-count pairs. Report graph recording,
prompt evaluation, and greedy decode separately. Exclude the first `warmup`
decode steps from the timed interval, while retaining their generated tokens.
Pass `prefill_chunk=1` to measure the one-token reference path.
`lookahead=true` tests overlapping decode on two devices and reports how
many draft tokens were proposed and accepted.
"""
function run(paths, prompt, placement...;
             capacity=length(prompt)+129, tokens=128, prefill_chunk=64, warmup=0,
             lookahead=false)
    isempty(prompt) && throw(ArgumentError("Supply at least one prompt token"))
    tokens >= 2 || throw(ArgumentError("Benchmark at least two generated tokens"))
    0 <= warmup <= tokens-2 || throw(ArgumentError("Warmup must leave at least one timed step"))
    capacity >= length(prompt) + tokens - 1 || throw(ArgumentError("Benchmark cache is too small"))
    model = Qwen4Runner.loadmodel(paths, placement...)
    session = nothing
    try
        recording_seconds = @elapsed session = Qwen4Runner.Session(model; capacity, prefill_chunk, lookahead)
        prompt_seconds = @elapsed predicted = Qwen4Runner.prefill!(session, prompt)
        if lookahead
            draft = Qwen4Runner.PromptDraft(prompt)
            warm = Qwen4Runner.generate_lookahead!(session, draft, predicted, warmup+1; stop_at_eos=false)
            decode_seconds = @elapsed result = Qwen4Runner.generate_lookahead!(
                session, draft, last(warm.tokens), tokens-warmup; stop_at_eos=false)
            generated = vcat(warm.tokens[1:end-1], result.tokens)
            proposed, accepted = result.proposed, result.accepted
        else
            generated = Vector{Int}(undef, tokens)
            generated[1] = predicted
            for i in 2:warmup+1
                generated[i] = Qwen4Runner.step!(session, generated[i-1])
            end
            decode_seconds = @elapsed for i in warmup+2:tokens
                generated[i] = Qwen4Runner.step!(session, generated[i-1])
            end
            proposed = accepted = 0
        end
        return (; prompt_tokens=length(prompt), capacity, prefill_chunk=length(session.batch_positions),
                recording_seconds, prompt_seconds, warmup, decode_seconds, lookahead, proposed, accepted,
                decode_tokens_per_second=(tokens-1-warmup)/decode_seconds,
                generated, text=Qwen4Runner.BR.decode(model.tokenizer, generated))
    finally
        isnothing(session) || close(session)
        close(model)
        for stage in model.stages
            Mantle.trimready!(Mantle.pool(stage.device), stage.device)
        end
    end
end

end
