#!/usr/bin/env python3
"""Checks lite-npu's chat formatting against llama.cpp.

Both run the model's own Jinja chat template, or the ones given with --template-file, on conversations with and
without tools, and must make the same tokens. --builtin-format also checks the format that lite-npu can write without
the template.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from verify_int8_accuracy import OPENER, llama_server
from verify_real_gguf import llama_env, run_cmd

CONVERSATIONS: list[list[tuple[str, str]]] = [
    [("user", "Hello, who are you?")],
    [("system", "Answer in one word."), ("user", "What is the capital of France?")],
    [("system", "  Be brief.\n"), ("user", "  Hi!  "), ("assistant", "Hello. How can I help?\n"),
     ("user", "def f(x):\n    return x + 1\n"), ("assistant", "It adds one."), ("user", "谢谢 😀")],
    [("user", "1 + 1?"), ("assistant", "<think>\nEasy sum.\n</think>\n\n2"), ("user", "And 2 + 2?")],
]


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the weather in a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city"},
            "days": {"type": "integer", "description": "How many days"}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get the time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}},
                       "required": ["city"]}}},
]


def tool_call(number: int, name: str, arguments: dict) -> dict:
    # Mistral's templates want IDs of 9 letters and digits.
    return {"id": f"call{number:05}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


TOOL_CONVERSATIONS: list[list[dict]] = [
    [{"role": "user", "content": "What is the weather in Paris?"}],
    [{"role": "system", "content": "Be brief."},
     {"role": "user", "content": "What is the weather in Zürich?"},
     {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "get_weather", {"city": "Zürich", "days": 2})]},
     {"role": "tool", "tool_call_id": "call00001", "name": "get_weather", "content": '{"sky": "clear", "t": 20.5}'},
     {"role": "assistant", "content": "Clear and 20.5 degrees."},
     {"role": "user", "content": "Thanks!"}],
]


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with OPENER.open(req, timeout=60) as r:
        return json.load(r)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--litenpu-runner", required=True, help="Path to test_real_gguf binary")
    parser.add_argument("--llama-dir", type=Path, required=True, help="Directory containing llama-server")
    parser.add_argument("--model", required=True, help="Path to a .gguf model with a chat template")
    parser.add_argument("--template-file", type=Path, action="append", default=[],
                        help="Jinja template to use instead of the model's own; can be repeated")
    parser.add_argument("--no-tools", action="append", default=[], metavar="NAME",
                        help="Name of a template file whose format has no tool calls")
    parser.add_argument("--builtin-format", action="store_true", help="Also check lite-npu's built-in format")
    args = parser.parse_args()

    llama_dir = args.llama_dir.resolve()
    for template in args.template_file or [None]:
        print(f"=== Chat format: {template.name if template else Path(args.model).name} ===")
        requests = [
            {"messages": [{"role": role, "content": text} for role, text in conversation],
             "add_generation_prompt": prompt, "chat_template_kwargs": {"enable_thinking": thinking}}
            for conversation in CONVERSATIONS for prompt, thinking in ((True, True), (True, False), (False, True))
        ]
        if template is None or template.name not in args.no_tools:
            requests += [{"messages": messages, "tools": TOOLS, "add_generation_prompt": True,
                          "chat_template_kwargs": {"enable_thinking": True}} for messages in TOOL_CONVERSATIONS]
        source = template.read_bytes().decode() if template else ""
        fields: list[str] = []
        for request in requests:
            thinking = request["chat_template_kwargs"]["enable_thinking"]
            fields += [json.dumps(request["messages"]), json.dumps(request["tools"]) if "tools" in request else "", "",
                       source, ("g" if request["add_generation_prompt"] else "") + ("t" if thinking else "")]
        lines = run_cmd([args.litenpu_runner, "--model", args.model, "--format-chat-json"],
                        stdin_bytes=("\0".join(fields) + "\0").encode()).splitlines()
        if len(lines) != len(requests):
            raise AssertionError(f"{len(requests)} requests, but {len(lines)} results")

        def check(request: dict, got: str) -> None:
            prompt = post(f"{url}/apply-template", request)["prompt"]
            tokens = post(f"{url}/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
            if got.startswith("error") or json.loads(got) != tokens:
                raise AssertionError(f"{json.dumps(request)} differs. llama.cpp's prompt: {prompt!r}\n"
                                     f"  lite-npu:  {got}\n  llama.cpp: {tokens}")

        extra = ["--jinja"] + (["--chat-template-file", str(template)] if template else [])
        with llama_server(llama_dir, args.model, 512, llama_env(llama_dir), extra) as url:
            for request, got in zip(requests, lines):
                check(request, got)
            if args.builtin_format:
                for conversation in CONVERSATIONS:
                    stdin = "\0".join(field for message in conversation for field in message)
                    check({"messages": [{"role": role, "content": text} for role, text in conversation]},
                          run_cmd([args.litenpu_runner, "--model", args.model, "--format-chat"],
                                  stdin_bytes=stdin.encode()))
        print(f"  PASS: {len(requests)} requests have the same tokens as in llama.cpp")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
