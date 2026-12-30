#!/usr/bin/env python3
"""Checks lite-npu's chat formatting against llama.cpp running the model's own Jinja chat template.

lite-npu recognizes a few known formats instead of interpreting the template, so a model whose template
differs in some detail would otherwise go unnoticed.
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


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with OPENER.open(req, timeout=60) as r:
        return json.load(r)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--litenpu-runner", required=True, help="Path to test_real_gguf binary")
    parser.add_argument("--llama-dir", type=Path, required=True, help="Directory containing llama-server")
    parser.add_argument("--model", required=True, help="Path to a .gguf model with a chat template")
    args = parser.parse_args()

    print(f"=== Chat format: {Path(args.model).name} ===")
    llama_dir = args.llama_dir.resolve()
    with llama_server(llama_dir, args.model, 512, llama_env(llama_dir), ["--jinja"]) as url:
        for i, conversation in enumerate(CONVERSATIONS):
            messages = [{"role": role, "content": text} for role, text in conversation]
            prompt = post(f"{url}/apply-template", {"messages": messages})["prompt"]
            expected = post(f"{url}/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
            stdin = "\0".join(field for message in conversation for field in message)
            got = json.loads(run_cmd([args.litenpu_runner, "--model", args.model, "--format-chat"],
                                     stdin_bytes=stdin.encode()))
            if got != expected:
                raise AssertionError(f"Conversation {i} differs. llama.cpp's prompt: {prompt!r}\n"
                                     f"  lite-npu:  {got}\n  llama.cpp: {expected}")
    print(f"  PASS: {len(CONVERSATIONS)} conversations have the same tokens as in llama.cpp")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
