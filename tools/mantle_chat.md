# Local Mantle chat API

Start the server from the Julia workspace that contains Mantle, BonsaiRunner
and JSON3. Each instance serves one model at `http://127.0.0.1:8092/v1`.
Use `/health` to check when the model is ready.

```sh
python3 tools/mantle_chat_server.py --device "7900 XTX"
```

Bonsai 27B is the default and loads its checkpoint through BonsaiRunner's
Julia artifacts. The existing `tools/bonsai_server.py` command still works.

For Qwen4, pass all checkpoint shards and the Mantle device placement.
This example uses two 400K-context sessions on two GPUs.

```sh
python3 tools/mantle_chat_server.py --model qwen4-35b-a3b \
  --gguf /path/to/checkpoint-00001-of-00002.gguf \
  --gguf /path/to/checkpoint-00002-of-00002.gguf \
  --placement "4000 Ada=19" --placement "7900 XTX=21" \
  --context 400256 --sessions 2 --prefill-chunk 1536 --lookahead
```

In OpenCode's [local provider example](../BonsaiRunner/README.md#local-api-and-opencode),
use the served model ID and set `tool_call` to `true`. For the Qwen4
configuration above, use `qwen4-35b-a3b`, set `limit.context` to
`400256` and `limit.output` to `32768`. `--max-output` defaults to 32768, Qwen's
recommendation. Reasoning alone often exceeds 4096 tokens, and a response cut off
by the limit ends the agent's turn. Requests without `max_tokens` may use the full
limit. OpenCode runs tools under its own permissions and sends their
results back through the chat API.

Requests share the resident model and cache exact token prefixes in the
configured number of session slots. The server allocates all slots at startup.
A request for a new conversation resets the least recently used slot, so with
one slot every other client evicts the agent's conversation and its next step
evaluates the whole prompt again. For Qwen4 at 400K context, each further slot
takes about 1.8 GB on the first device and 3.2 GB on the second in the
placement above. Set `cache_prompt: false` for a fresh-state
comparison. Responses report cached tokens and support streamed chat completions.
The server binds to loopback.

Qwen4 reasons by default. `reasoning_effort` selects `off`, `low`, `high` or
`xhigh`, and `--reasoning-effort` sets the server default. Reasoning streams as
`reasoning_content`. Set `reasoning` to `true` in OpenCode's model entry to show it.
The server remembers the exact tokens of each assistant turn it generated, keyed by tool
call ID or text. Later requests replay those turns token for token, so the cached
state stays valid even when the client omits the reasoning.

Qwen4 samples with Qwen's recommendations unless the request sets `temperature`,
`top_p`, `top_k` (at most 40), `min_p`, `presence_penalty` or `seed`. The defaults
are `temperature` 1.0, `top_p` 0.95 and `top_k` 20 with reasoning, and
`temperature` 0.7, `top_p` 0.8, `top_k` 20 and `presence_penalty` 1.5 without it.
`temperature` 0 is greedy. The device ranks the 40 best logits, and the host
samples among them. The presence penalty counts tokens generated in the current
response. Bonsai decodes greedily and rejects a nonzero `temperature`.

The same tool call can return the same result several times in a row. From the
second repetition on, the server appends a note to that tool result. At the fourth,
it answers with a stop message instead of running the model. OpenCode's own doom-loop
check only compares calls within one model step, so it misses such repetitions.

The Bonsai and Qwen4 adapters accept OpenAI function definitions, assistant
tool calls and tool results. They support `tool_choice` values `auto` and `none`.
Tool-call completions work with streaming and non-streaming requests.
Message content uses text, including tool results.

## Adding a runner

Pass `--model <id> --adapter <file.jl>`. Supply adapter-specific settings with
`--model-options '{"key":"value"}'`. Julia receives them as `config.model_options`.
The adapter defines these methods on the `MantleChat` module, using the
runner's model and session types for dispatch.

- `load_model(::Val{Symbol("<id>")}, config)` opens the model.
- `start_session(model, config)` creates its reusable sequence state.
- `prompt_ids(model, messages)`, `decode_text(model, ids)` and
  `end_token(model)` implement its chat template and tokenizer.
- `advance!(session, ids)` and `advance!(session, token)` consume input and
  return the next token. `reset_session!(session)` clears sequence state.
- `configure!(session, request)` applies the request's `sampling` options and
  `reasoning_effort` before the prompt is evaluated. The default accepts only
  greedy decoding.
- `close(session)` and `close(model)` release their resources.

The [Bonsai adapter](bonsai_chat.jl) uses the shared generation loop. The
[Qwen4 adapter](qwen4_chat.jl) also uses the runner's existing lookahead
implementation when requested.

Function-capable adapters can specialize `chat_prompt(model, request)` to
format the conversation and return its token IDs and an output format. That
format controls `decode_output`, `split_reasoning`, `visible_text` and
`output_tool_calls`. An assistant message with a `raw` entry holds the exact
tokens this server generated for that turn.
The shared transport turns those calls into OpenAI-compatible responses.
