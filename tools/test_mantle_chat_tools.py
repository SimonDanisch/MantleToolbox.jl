"""Verify a client-owned function round trip against a Mantle chat server."""

import argparse
import json
import urllib.request


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_label",
        "description": "Retrieve the label for a key and a revision number.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "revision": {"type": "integer"}},
            "required": ["key", "revision"],
        },
    },
}


def request(base_url, model, messages, *, stream, effort):
    payload = {"model": model, "messages": messages, "tools": [TOOL], "stream": stream,
               "max_tokens": 2048, "reasoning_effort": effort, "seed": 1}
    req = urllib.request.Request(base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        if not stream:
            choice = json.load(response)["choices"][0]
            assert "</think>" not in (choice["message"]["content"] or ""), choice
            return choice
        events = [line.decode().strip()[6:] for line in response if line.startswith(b"data: ")]
    assert events.pop() == "[DONE]"
    choices = [choice for event in events for choice in json.loads(event)["choices"]]
    deltas = [choice["delta"] for choice in choices]
    content = "".join(delta.get("content", "") for delta in deltas)
    calls = [{k: v for k, v in call.items() if k != "index"}
             for delta in deltas for call in delta.get("tool_calls", [])]
    assert "<tool_call>" not in content, content
    assert "</think>" not in content, content
    return {"message": {"role": "assistant", "content": content, "tool_calls": calls},
            "finish_reason": choices[-1]["finish_reason"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--reasoning-effort", default="high")
    args = parser.parse_args()
    messages = [{"role": "user", "content":
        "Call lookup_label with key amber and revision 7. After receiving the result, "
        "reply with the returned label exactly. Do not invent a label."}]
    for stream in (False, True):
        choice = request(args.base_url, args.model, messages, stream=stream, effort=args.reasoning_effort)
        assert choice["finish_reason"] == "tool_calls", choice
        message = choice["message"]
        (call,) = message["tool_calls"]
        assert call["function"]["name"] == "lookup_label", call
        assert json.loads(call["function"]["arguments"]) == {"key": "amber", "revision": 7}, call
        label = "orchid-73d2"
        turns = messages + [message, {"role": "tool", "tool_call_id": call["id"], "content": label}]
        answer = request(args.base_url, args.model, turns, stream=stream, effort=args.reasoning_effort)
        assert answer["finish_reason"] == "stop", answer
        assert label in answer["message"]["content"], answer
        print(f"PASS: {'streaming' if stream else 'non-streaming'} function round trip", flush=True)


if __name__ == "__main__":
    main()
