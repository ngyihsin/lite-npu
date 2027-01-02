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
import urllib.request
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
CHATS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [{"role": "system", "content": "Answer in one word."}, {"role": "user", "content": "Which planet is the largest?"}],
    [{"role": "user", "content": "My name is Ada."}, {"role": "assistant", "content": "Hello Ada!"}, {"role": "user", "content": "What is my name?"}],
]
CITY = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 30}, "country": {"enum": ["France", "Spain"]}},
        "required": ["city", "country"], "additionalProperties": False}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city", "strict": True, "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "maxLength": 30}}, "required": ["city"], "additionalProperties": False}}}
KEY = "test-key"


def library_reply(runner, model, prompt, tokens):
    out = subprocess.run(
        [runner, "--model", model, "--prompt", prompt, "--tokens", str(tokens), "--json", "--no-parity"],
        check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", timeout=300)
    return json.loads(out.stdout.strip().splitlines()[-1])


def check_chats(client, url, common, check):
    def post(path, body):
        request = urllib.request.Request(url.removesuffix("/v1") + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(request, timeout=60) as r:
            return json.load(r)

    def stream(**options):
        """Puts the message together, as an application does."""
        content, finish, calls = "", None, {}
        for event in client.chat.completions.create(stream=True, **common, **options):
            for choice in event.choices:
                content += choice.delta.content or ""
                finish = choice.finish_reason or finish
                for part in choice.delta.tool_calls or []:
                    call = calls.setdefault(part.index, ["", ""])
                    call[0] += part.function.name or ""
                    call[1] += part.function.arguments or ""
        return content, finish, list(calls.values())

    def whole(what, **options):
        r = client.chat.completions.create(**common, **options)
        message = r.choices[0].message
        calls = [[c.function.name, c.function.arguments] for c in message.tool_calls or []]
        got = stream(**options)
        check(got == (message.content or "", r.choices[0].finish_reason, calls), f"{what}: the stream is {got}")
        return r, calls

    for chat in CHATS:
        what = repr(chat[-1]["content"])
        r, _ = whole(what, messages=chat)
        prompt = post("/apply-template", {"messages": chat})["prompt"]
        plain = client.completions.create(prompt=prompt, **common)
        check(r.choices[0].message.content == plain.choices[0].text, f"{what}: {r.choices[0].message.content!r} instead of {plain.choices[0].text!r}")
        check(r.usage.prompt_tokens == plain.usage.prompt_tokens,
              f"{what}: {r.usage.prompt_tokens} prompt tokens instead of {plain.usage.prompt_tokens}")

    common = {**common, "max_tokens": 100}
    r, _ = whole("JSON", messages=CHATS[0], response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": CITY, "strict": True}})
    answer = json.loads(r.choices[0].message.content)
    check(answer["country"] in ("France", "Spain") and set(answer) == {"city", "country"}, f"JSON: {answer}")
    ask = [{"role": "user", "content": "What is the weather in Paris?"}]
    for choice in ("auto", "required", {"type": "function", "function": {"name": "get_weather"}}):
        r, calls = whole(f"tool_choice {choice}", messages=ask, tools=[TOOL], tool_choice=choice, parallel_tool_calls=False)
        check(r.choices[0].finish_reason == "tool_calls" and len(calls) == 1 and calls[0][0] == "get_weather" and
              "Paris" in json.loads(calls[0][1])["city"], f"tool_choice {choice}: {calls}, {r.choices[0].message.content!r}")
    r, _ = whole("logprobs", messages=CHATS[0], logprobs=True, top_logprobs=2)
    tokens = r.choices[0].logprobs.content
    check(len(tokens) == r.usage.completion_tokens and all(t.token == t.top_logprobs[0].token for t in tokens), "logprobs: not the most likely tokens")
    check(b"".join(bytes(t.bytes) for t in tokens).decode() == r.choices[0].message.content, "logprobs: not the tokens of the reply")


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
    parser.add_argument("--chat", action="store_true", help="also check chats and tool calls; for a model that can do both")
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

        if args.chat:
            check_chats(client, server.url, common, check)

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
    print(f"OK: {os.path.basename(args.model)}, {len(PROMPTS)} prompts alone, at once, in a stream, in a list and from the cache"
          + (", chats, JSON and tool calls" if args.chat else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
