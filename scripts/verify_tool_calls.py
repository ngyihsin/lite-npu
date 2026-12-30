#!/usr/bin/env python3
"""Lets a real model call a tool with lite-npu, streaming, and use the result.

The deltas must add up to the final message, as a client of OpenAI's API would put them together.
"""

import argparse
import json
import subprocess
import sys

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Name of the city"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get the current time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Name of the city"}},
                       "required": ["city"]}}},
]


def answer(runner: str, model: str, messages: list[dict]) -> dict:
    fields = [json.dumps(messages), json.dumps(TOOLS)]
    out = subprocess.run([runner, "--model", model, "--answer-chat", "--tokens", "400"],
                         input="\0".join(fields).encode() + b"\0", stdout=subprocess.PIPE, check=True).stdout
    *deltas, message = [json.loads(line) for line in out.decode().splitlines()]
    built: dict = {"role": "assistant", "content": ""}
    for delta in deltas:
        for key in ("reasoning_content", "content"):
            if key in delta:
                built[key] = built.get(key, "") + delta[key]
        for call in delta.get("tool_calls", []):
            calls = built.setdefault("tool_calls", [])
            index = call.pop("index")
            if index == len(calls):
                calls.append(call)
            else:
                calls[index]["function"]["arguments"] += call["function"]["arguments"]
    if built != message:
        sys.exit(f"The deltas do not add up to the message:\n{built}\n{message}")
    return message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litenpu-runner", required=True, help="test_real_gguf")
    parser.add_argument("--model", required=True)
    parser.add_argument("--no-result", action="store_true", help="for a model that ignores the result, such as Llama 3.2 1B")
    args = parser.parse_args()

    messages = [{"role": "user", "content": "What is the weather in Paris right now?"}]
    reply = answer(args.litenpu_runner, args.model, messages)
    print(json.dumps(reply, ensure_ascii=False))
    calls = reply.get("tool_calls", [])
    if len(calls) != 1 or calls[0]["function"]["name"] != "get_weather":
        sys.exit("Expected one call of get_weather")
    city = json.loads(calls[0]["function"]["arguments"]).get("city", "")
    if "paris" not in city.lower():
        sys.exit("Expected Paris as the city")
    if args.no_result:
        return

    messages += [reply, {"role": "tool", "tool_call_id": calls[0]["id"], "name": "get_weather",
                         "content": json.dumps({"temperature_celsius": 17, "sky": "rain"})}]
    reply = answer(args.litenpu_runner, args.model, messages)
    print(json.dumps(reply, ensure_ascii=False))
    if "17" not in reply["content"]:
        sys.exit("Expected the temperature from the tool in the answer")


if __name__ == "__main__":
    main()
