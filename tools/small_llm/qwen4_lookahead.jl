rollback_state(state::NamedTuple{(:conv, :recurrent)}) = (state.conv, state.recurrent)
rollback_state(state::NamedTuple{(:key, :value, :index, :ring)}) = (state.ring,)

function copy_state!(g, pairs; name)
    for (dst, src) in pairs
        launch(g, BR.copy_kernel!, (dst, src, Int32(length(src))), length(src); name)
    end
    return nothing
end

mutable struct PromptDraft
    three_tokens::Dict{NTuple{3,Int},Int}
    two_tokens::Dict{NTuple{2,Int},Int}
    one_token::Dict{Int,Int}
    history::NTuple{3,Int}
end

function PromptDraft(prompt)
    draft = PromptDraft(Dict{NTuple{3,Int},Int}(), Dict{NTuple{2,Int},Int}(),
                        Dict{Int,Int}(), (-1, -1, -1))
    for token in prompt
        observe!(draft, Int(token))
    end
    return draft
end

function observe!(draft::PromptDraft, token)
    a, b, c = draft.history
    a >= 0 && (draft.three_tokens[(a, b, c)] = token)
    b >= 0 && (draft.two_tokens[(b, c)] = token)
    c >= 0 && (draft.one_token[c] = token)
    draft.history = (b, c, token)
    return nothing
end

function draft_next!(draft::PromptDraft, token)
    observe!(draft, token)
    _, a, b = draft.history
    return get(draft.three_tokens, draft.history,
               get(draft.two_tokens, (a, b), get(draft.one_token, b, nothing)))
end

function generate_lookahead!(s, draft, token, count; stop_at_eos, on_tokens=nothing)
    require_session(s)
    s.position + max(0, count - 1) <= s.capacity || throw(ArgumentError("Qwen4 cache is full"))
    first, second = s.stages
    draft_stage = first.lookahead.draft
    restore = first.lookahead.restore
    eos = s.model.tokenizer.eos
    tokens = Int[]
    sizehint!(tokens, count)
    proposed = 0
    accepted = 0
    residual = nothing
    try
        for i in 1:count
            stop_at_eos && token == eos && break
            push!(tokens, token)
            on_tokens === nothing || on_tokens(tokens)
            i == count && break
            history = if isnothing(residual)
                h = prepare_tokens!(s, s.token_embedding, s.ngram_embedding, s.positions,
                                    (token,), s.position, s.history)
                residual = fetch(submit_stage!(first.decode, s.token_embedding, s.positions, s.ngram_embedding))
                h
            else
                s.positions[1] = Int32(s.position + 1)
                TokenHistory((token, s.history.tokens[1]))
            end
            guess = draft_next!(draft, token)
            result = submit_stage!(second.decode, residual, s.positions, s.ngram_embedding)
            residual = nothing
            draft_result = if i + 1 < count && !isnothing(guess) && !(stop_at_eos && guess == eos)
                proposed += 1
                prepare_tokens!(s, s.token_embedding, s.ngram_embedding, s.positions,
                                (guess,), s.position + 1, history)
                submit_stage!(draft_stage, s.token_embedding, s.positions, s.ngram_embedding)
            else
                nothing
            end
            token = choose_token(s, fetch(result))
            if !isnothing(draft_result)
                candidate = fetch(draft_result)
                if token == guess
                    accepted += 1
                    residual = candidate
                else
                    # The cache is append-only. A later real token overwrites the
                    # rejected entry. Restore the recurrent state and pooling rings.
                    Mantle.run!(restore)
                    Mantle.waitfor!(restore)
                end
            end
            s.position += 1
            s.history = history
        end
    catch
        s.failed = true
        rethrow()
    end
    return (; tokens, proposed, accepted, next_token=token)
end
