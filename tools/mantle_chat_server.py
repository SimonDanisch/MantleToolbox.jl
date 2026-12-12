"""Serve one local Mantle text model through the OpenAI chat API."""

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import uuid


WORKER_PATH = Path(__file__).with_name("mantle_chat_worker.jl")
EVENT_PREFIX = "MANTLE_CHAT:"
FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# OpenAI effort names map to the efforts Qwen4's template supports.
REASONING_EFFORTS = {"off": "off", "none": "off", "minimal": "low", "low": "low",
                     "medium": "high", "high": "high", "xhigh": "xhigh"}
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed")
# An identical tool call that returns an identical result is annotated from its
# second repetition on, and the server stops answering with tool calls at the
# fourth. OpenCode's own doom-loop check only compares calls within one step.
REPEAT_NOTE_FROM = 2
REPEAT_STOP_AT = 4


class GeneratedTurns:
    """Exact token IDs of assistant turns this server generated, by tool call ID or text."""

    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.turns = OrderedDict()
        self.lock = threading.Lock()

    def put(self, keys, raw):
        with self.lock:
            for key in keys:
                self.turns[key] = raw
                self.turns.move_to_end(key)
            while len(self.turns) > self.capacity:
                self.turns.popitem(last=False)

    def get(self, keys):
        with self.lock:
            return next((self.turns[key] for key in keys if key in self.turns), None)


def turn_keys(content, calls):
    """Keys that identify an assistant turn. A turn without text or calls has none."""
    if calls:
        return [("call", call["id"]) for call in calls]
    return [("text", content)] if content else []


def exchange_key(assistant, results):
    calls = [(call["function"]["name"], json.dumps(call["function"]["arguments"], sort_keys=True))
             for call in assistant["tool_calls"]]
    return json.dumps([calls, [result["content"] for result in results]])


def annotate_repeats(messages):
    """Annotate repeated identical tool exchanges and return the length of the final run.

    Every repetition is annotated wherever it occurs, so earlier turns render
    the same way in later requests and the cached prefix stays valid.
    """
    run, previous, i = 0, None, 0
    while i < len(messages):
        message = messages[i]
        if message["role"] != "assistant" or not message.get("tool_calls"):
            if message["role"] != "tool":
                run, previous = 0, None
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        results = messages[i+1:j]
        key = exchange_key(message, results)
        run = run + 1 if key == previous else 1
        previous = key
        if run >= REPEAT_NOTE_FROM and results:
            results[-1]["content"] += (
                f"\n\n[Model server note: this exact call returned this exact result {run} times "
                "in a row. Repeating it cannot change the result. Read the result, then change "
                "the arguments or the approach, or ask the user.]")
        i = j
    return run


class Worker:
    def __init__(self, project, config):
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.events = queue.Queue()
        self.process = subprocess.Popen(
            ["julia", "--startup-file=no", "--threads=2", f"--project={project}", str(WORKER_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", bufsize=1,
        )
        threading.Thread(target=self.read_events, daemon=True).start()
        try:
            self.write(config)
        except OSError:
            self.close()
            raise

    def read_events(self):
        try:
            for line in self.process.stdout:
                if not line.startswith(EVENT_PREFIX):
                    print(line, end="", flush=True)
                    continue
                event = json.loads(line[len(EVENT_PREFIX):])
                if event["type"] == "ready":
                    self.ready.set()
                    print("Mantle chat worker ready", flush=True)
                else:
                    self.events.put(event)
        finally:
            self.ready.clear()
            self.events.put({"type": "error", "status": 503, "message": "Inference worker exited"})

    def write(self, payload):
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()


def normalize_request(payload, config, generated):
    if not isinstance(payload, dict):
        raise ValueError("The request must be a JSON object")
    effort = payload.get("reasoning_effort") or config["reasoning_effort"]
    if effort not in REASONING_EFFORTS:
        raise ValueError("reasoning_effort must be one of " + ", ".join(REASONING_EFFORTS))
    effort = REASONING_EFFORTS[effort]
    sampling = {}
    for key in SAMPLING_KEYS:
        value = payload.get(key)
        if value is None:
            continue
        integral = key in ("top_k", "seed")
        if type(value) is bool or not isinstance(value, int if integral else (int, float)):
            raise ValueError(f"{key} must be {'an integer' if integral else 'a number'}")
        sampling[key] = value
    if payload.get("model", config["model"]) != config["model"]:
        raise ValueError(f'This server serves {config["model"]}')
    choice = payload.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise ValueError("tool_choice must be auto or none")
    tools = payload.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array of function definitions")
    tools = [] if choice == "none" else [normalize_tool(tool) for tool in tools]
    names = {tool["function"]["name"] for tool in tools}
    if len(names) != len(tools):
        raise ValueError("Function names must be unique")
    if payload.get("n", 1) != 1 or payload.get("stop"):
        raise ValueError("This endpoint supports one completion and the model's end token")
    maximum = payload.get("max_completion_tokens")
    if maximum is None:
        maximum = payload.get("max_tokens")
    if maximum is not None and (type(maximum) is not int or not 1 <= maximum <= config["max_output"]):
        raise ValueError(f'max_tokens must be between 1 and {config["max_output"]}')
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Supply at least one message")
    normalized = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system", "developer", "user", "assistant", "tool"
        ):
            raise ValueError("Unsupported chat role")
        role = message["role"]
        content = message.get("content")
        calls = message.get("tool_calls") or []
        if calls and (role != "assistant" or not isinstance(calls, list)):
            raise ValueError("Only assistant messages may have tool calls")
        if content is None and role == "assistant" and calls:
            content = ""
        if isinstance(content, list):
            if any(not isinstance(part, dict) or part.get("type") != "text" or
                   not isinstance(part.get("text"), str) for part in content):
                raise ValueError("Only text content is supported")
            content = "\n".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise ValueError("Message content must be text")
        turn = {"role": role, "content": content}
        if calls:
            turn["tool_calls"] = [normalize_tool(call, history=True) for call in calls]
        if role == "tool":
            turn["tool_call_id"] = call_id(message, "tool_call_id")
        if role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str):
                turn["reasoning"] = reasoning
            raw = generated.get(turn_keys(content, turn.get("tool_calls")))
            if raw is not None:
                turn["raw"] = raw
        normalized.append(turn)
    repeats = annotate_repeats(normalized)
    return {"messages": normalized, "max_tokens": maximum, "reasoning_effort": effort,
            "sampling": sampling, "repeats": repeats,
            "cache_prompt": payload.get("cache_prompt", True) is not False, "tools": tools}


def call_id(obj, key):
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must identify the corresponding tool call")
    return value


def normalize_tool(tool, *, history=False):
    if not isinstance(tool, dict) or tool.get("type") != "function":
        raise ValueError("Only function tools are supported")
    function = tool.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not (
        FUNCTION_NAME.fullmatch(function["name"])
    ):
        raise ValueError("Invalid function name")
    if history:
        args = function.get("arguments")
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError("Function arguments must be a JSON object")
        return {"type": "function", "id": call_id(tool, "id"),
                "function": {"name": function["name"], "arguments": args}}
    if function.get("parameters") is not None and not isinstance(function["parameters"], dict):
        raise ValueError("Function parameters must be a JSON Schema object")
    return tool


class ChatHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error_json(self, status, message):
        self.send_json(status, {"error": {"message": message}})

    def do_GET(self):
        worker = self.server.worker
        if self.path == "/health":
            ready = worker.ready.is_set()
            state = "ok" if ready else "loading" if worker.process.poll() is None else "failed"
            return self.send_json(200 if ready else 503, {"status": state})
        if self.path == "/v1/models":
            model = {"id": self.server.config["model"], "object": "model", "owned_by": "local"}
            return self.send_json(200, {"object": "list", "data": [model]})
        self.error_json(404, "Not found")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error_json(404, "Not found")
        config, worker = self.server.config, self.server.worker
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= max(2_000_000, 32 * config["context"]):
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(size))
            request = normalize_request(payload, config, self.server.generated)
        except (ValueError, KeyError, TypeError) as err:
            return self.error_json(400, str(err))
        print(f'request: {len(request["messages"])} messages, effort {request["reasoning_effort"]}, '
              f'sampling {request["sampling"] or "model defaults"}, identical tool exchanges '
              f'{request["repeats"]}', flush=True)
        if request["repeats"] >= REPEAT_STOP_AT:
            name = next(m for m in reversed(request["messages"]) if m.get("tool_calls"))
            name = name["tool_calls"][0]["function"]["name"]
            return self.stopped(payload, config["model"], (
                f"I stopped: `{name}` was called {request['repeats']} times in a row with the same "
                "arguments and returned the same result each time. Repeating it cannot help. "
                "Tell me how to proceed."))
        del request["repeats"]
        with worker.lock:
            if not worker.ready.is_set() or worker.process.poll() is not None:
                return self.error_json(503, "Inference worker is unavailable. Check /health.")
            try:
                worker.write(request)
            except (OSError, ValueError):
                return self.error_json(503, "Inference worker exited")
            first = worker.events.get()
            if first["type"] == "error":
                return self.error_json(first["status"], first["message"])
            self.completion(first, payload, config["model"], worker.events,
                            think_closed=request["reasoning_effort"] == "off")

    def stopped(self, payload, model, text):
        """Answer with `text` without running the model."""
        common = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": model}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if not payload.get("stream"):
            message = {"role": "assistant", "content": text}
            return self.send_json(200, {**common, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for delta, reason in (({"role": "assistant", "content": text}, None), ({}, "stop")):
            chunk = {**common, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        options = payload.get("stream_options")
        if isinstance(options, dict) and options.get("include_usage"):
            chunk = {**common, "object": "chat.completion.chunk", "choices": [], "usage": usage}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def completion(self, first, payload, model, events, think_closed):
        stream = bool(payload.get("stream"))
        options = payload.get("stream_options")
        include_usage = isinstance(options, dict) and options.get("include_usage")
        common = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": model}
        disconnected = False

        def send_event(event):
            nonlocal disconnected
            if disconnected:
                return
            try:
                data = "[DONE]" if event is None else json.dumps(event)
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()
            except OSError:
                disconnected = True

        def chunk(delta, reason=None, usage=None):
            response = {**common, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            if usage is not None:
                response["usage"] = usage
            send_event(response)

        if stream:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunk({"role": "assistant", "content": ""})
            except OSError:
                disconnected = True
        parts, reasoning, calls = [], [], []
        # Drain the request even if the client disconnects. The next request
        # must start with an empty event queue.
        while True:
            event = events.get()
            if event["type"] == "tool_call":
                call = {"id": "call_" + uuid.uuid4().hex, "type": "function",
                        "function": {"name": event["name"], "arguments": json.dumps(event["arguments"])}}
                if stream:
                    chunk({"tool_calls": [{"index": len(calls), **call}]})
                calls.append(call)
                continue
            if event["type"] == "reasoning":
                reasoning.append(event["text"])
                if stream:
                    chunk({"reasoning_content": event["text"]})
                continue
            if event["type"] != "token":
                break
            parts.append(event["text"])
            if stream:
                chunk({"content": event["text"]})
        if event["type"] == "done":
            self.server.generated.put(turn_keys("".join(parts), calls),
                                      {"tokens": event["tokens"], "think_closed": think_closed})
        if event["type"] == "error":
            if stream:
                send_event({"error": {"message": event["message"]}})
            else:
                self.error_json(event["status"], event["message"])
            return
        usage = {"prompt_tokens": first["prompt_tokens"],
                 "completion_tokens": event["completion_tokens"],
                 "total_tokens": first["prompt_tokens"] + event["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": first["cached_tokens"]}}
        if stream:
            chunk({}, event["finish_reason"], None if include_usage else usage)
            if include_usage:
                send_event({**common, "object": "chat.completion.chunk", "choices": [], "usage": usage})
            send_event(None)
        else:
            message = {"role": "assistant", "content": "".join(parts)}
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            if calls:
                message["tool_calls"] = calls
                message["content"] = message["content"] or None
            self.send_json(200, {**common, "object": "chat.completion",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": event["finish_reason"]}],
                "usage": usage, "timings": {key: event[key] for key in ("prefill_seconds", "decode_seconds")}})


def main(default_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="workspace Julia project")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--model", default="bonsai-27b")
    parser.add_argument("--adapter", type=Path, help="local Julia adapter for the selected model ID")
    parser.add_argument("--model-options", type=json.loads, default={},
                        help="JSON object passed to the Julia adapter")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device", default=default_device, help="Mantle device selector")
    placement.add_argument("--placement", action="append", default=[], metavar="DEVICE=LAYERS")
    parser.add_argument("--gguf", type=Path, action="append", default=[], help="Qwen4 GGUF shard")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--max-output", type=int)
    parser.add_argument("--sessions", type=int, default=2, help="resident conversation slots")
    parser.add_argument("--prefill-chunk", type=int, default=64, help="Qwen4 prompt batch size")
    parser.add_argument("--lookahead", action="store_true", help="overlap Qwen4 decode on two devices")
    parser.add_argument("--reasoning-effort", choices=sorted(REASONING_EFFORTS), default="high",
                        help="effort for requests that do not set reasoning_effort")
    args = parser.parse_args()
    if args.max_output is None:
        # Qwen recommends 32768 output tokens; reasoning alone often exceeds 4096.
        args.max_output = min(32768, args.context - 1)
    if not 1 <= args.max_output < args.context or args.sessions < 1 or args.prefill_chunk < 1:
        parser.error("Supply positive session, batch and output limits, with output below context")
    if not isinstance(args.model_options, dict):
        parser.error("--model-options must be a JSON object")
    if args.adapter is None and args.model not in ("bonsai-27b", "qwen4-35b-a3b"):
        parser.error("Supply --adapter for an additional model")
    if args.adapter is None and args.model == "bonsai-27b" and (
        args.gguf or args.placement or args.lookahead
    ):
        parser.error("GGUF shards, layer placement and lookahead apply to Qwen4")
    if args.adapter is None and args.model == "qwen4-35b-a3b" and not args.gguf:
        parser.error("Supply all Qwen4 checkpoint shards with --gguf")
    config = vars(args).copy()
    del config["port"], config["project"]
    config["adapter"] = str(args.adapter.resolve(strict=True)) if args.adapter else None
    config["gguf"] = [str(path.resolve(strict=True)) for path in args.gguf]
    placements = []
    for selection in args.placement:
        try:
            device, layers = selection.rsplit("=", 1)
            layers = int(layers)
            if not device or layers < 1:
                raise ValueError
        except ValueError:
            parser.error("--placement must have the form DEVICE=LAYERS")
        placements.append({"device": device, "layers": layers})
    if args.lookahead and len(placements) != 2:
        parser.error("--lookahead requires two device placements")
    config["placement"] = placements
    with ThreadingHTTPServer(("127.0.0.1", args.port), ChatHandler) as server:
        server.config = config
        server.generated = GeneratedTurns()
        server.worker = Worker(args.project.resolve(), config)
        try:
            print(f"Serving {args.model} at http://127.0.0.1:{server.server_port}/v1", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.worker.close()


if __name__ == "__main__":
    main()
