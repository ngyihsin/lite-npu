#!/usr/bin/env python3
"""Checks litenpu_server with a real model: replies through OpenAI's own client have to be those of the library.

Needs the openai package. Example:
  python3 scripts/verify_server.py --server build/litenpu_server --litenpu-runner build/test_real_gguf --model model.gguf
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import warnings

import openai

PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a little",
    "def fibonacci(n):\n",
    "Die Hauptstadt von Österreich ist",
    "1, 2, 3, 4,",
    "Water boils at a temperature of",
]
KEY = "test-key"


def library_reply(runner, model, prompt, tokens):
    out = subprocess.run(
        [runner, "--model", model, "--prompt", prompt, "--tokens", str(tokens), "--json", "--no-parity"],
        check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", timeout=300)
    return json.loads(out.stdout.strip().splitlines()[-1])


class Server:
    def __init__(self, path, model, slots, slot_tokens):
        env = dict(os.environ, LITENPU_API_KEY=KEY)
        self.process = subprocess.Popen(
            [path, "-m", model, "--port", "0", "-np", str(slots), "-c", str(slots * slot_tokens), "--kv-type", "f32", "--no-log"],
            stdout=subprocess.PIPE, text=True, env=env)
        timer = threading.Timer(300, self.process.kill)
        timer.start()
        line = self.process.stdout.readline()
        timer.cancel()
        match = re.search(r"http://127\.0\.0\.1:\d+", line)
        if not match:
            self.process.kill()
            raise SystemExit(f"The server did not start: {line!r}")
        self.url = match.group() + "/v1"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            status = self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise SystemExit("The server did not stop") from None
        if status != 0 and os.name != "nt":
            raise SystemExit(f"The server ended with status {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--litenpu-runner", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=DeprecationWarning)  # the client has one for this endpoint
    failures = []

    def check(ok, what):
        if not ok:
            failures.append(what)
            print("FAILED:", what)

    expected = {p: library_reply(args.litenpu_runner, args.model, p, args.tokens) for p in PROMPTS}
    with Server(args.server, args.model, 4, 256) as server:
        client = openai.OpenAI(base_url=server.url, api_key=KEY, max_retries=0, timeout=300)
        name = client.models.list().data[0].id
        common = {"model": name, "max_tokens": args.tokens, "temperature": 0}

        def whole(prompt):
            r = client.completions.create(prompt=prompt, **common)
            return r.choices[0].text, r.usage.prompt_tokens, r.usage.prompt_tokens_details.cached_tokens

        def stream(prompt):
            text = ""
            usage = None
            for event in client.completions.create(prompt=prompt, stream=True, stream_options={"include_usage": True}, **common):
                text += "".join(c.text for c in event.choices)
                usage = event.usage or usage
            return text, usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens

        def compare(how, prompt, result):
            text, prompt_tokens, _ = result
            want = expected[prompt]
            check(text == want["generated_text"], f"{how}, {prompt!r}: {text!r} instead of {want['generated_text']!r}")
            check(prompt_tokens == len(want["prompt_tokens"]), f"{how}, {prompt!r}: {prompt_tokens} prompt tokens")

        for prompt in PROMPTS:
            compare("alone", prompt, whole(prompt))
        # More than there are slots, half of them as a stream.
        with concurrent.futures.ThreadPoolExecutor(len(PROMPTS)) as pool:
            jobs = [pool.submit(stream if i % 2 else whole, p) for i, p in enumerate(PROMPTS)]
            for prompt, job in zip(PROMPTS, jobs):
                compare("at once", prompt, job.result())
        r = client.completions.create(prompt=PROMPTS[:3], **common)
        for prompt, choice in zip(PROMPTS, sorted(r.choices, key=lambda c: c.index)):
            check(choice.text == expected[prompt]["generated_text"], f"in a list, {prompt!r}: {choice.text!r}")

        # The same prompt again comes from the cache, except its last token.
        whole(PROMPTS[0])
        again = whole(PROMPTS[0])
        check(again[2] == again[1] - 1, f"only {again[2]} tokens of {again[1]} came from the cache")
        compare("from the cache", PROMPTS[0], again)

        # Errors arrive as the client's own exceptions.
        for what, kind, options in [
            ("n", openai.BadRequestError, {"n": 2}),
            ("a long prompt", openai.BadRequestError, {"prompt": "word " * 300}),
        ]:
            try:
                client.completions.create(**{"prompt": "a", **common, **options})
                check(False, f"{what} was accepted")
            except kind:
                pass
        try:
            openai.OpenAI(base_url=server.url, api_key="wrong", max_retries=0).models.list()
            check(False, "a wrong key was accepted")
        except openai.AuthenticationError:
            pass

    if failures:
        print(f"{len(failures)} failures")
        return 1
    print(f"OK: {os.path.basename(args.model)}, {len(PROMPTS)} prompts alone, at once, in a stream, in a list and from the cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
