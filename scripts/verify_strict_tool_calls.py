#!/usr/bin/env python3
"""Lets a real model call tools with a grammar, and checks each call against the schema of its tool."""

import argparse
import json
import re
import subprocess
import sys

UNITS = ["celsius", "fahrenheit"]
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the weather forecast for a city",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["city", "unit", "days"], "properties": {
            "city": {"type": "string", "minLength": 2, "maxLength": 40},
            "unit": {"enum": UNITS},
            "days": {"type": "integer", "minimum": 1, "maximum": 7}}}}},
    {"type": "function", "function": {
        "name": "send_email", "description": "Send an email",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["to", "subject"], "properties": {
            "to": {"type": "string", "format": "email"},
            "subject": {"type": "string", "maxLength": 60},
            "urgent": {"type": "boolean"}}}}},
]
# The question, and the tool that is right for it.
QUESTIONS = [("What is the weather in Paris for the next 3 days?", "get_weather"),
             ("Write to bob@example.com that the meeting is at 5.", "send_email"),
             ("Tell me a joke.", None)]


def is_valid(name: str, a: object) -> bool:
    # Written by hand, so that it does not share mistakes with the code under test.
    if not isinstance(a, dict):
        return False
    if name == "get_weather":
        return (set(a) == {"city", "unit", "days"} and isinstance(a["city"], str) and 2 <= len(a["city"]) <= 40
                and a["unit"] in UNITS and type(a["days"]) is int and 1 <= a["days"] <= 7)
    if name == "send_email":
        return ({"to", "subject"} <= set(a) <= {"to", "subject", "urgent"} and isinstance(a["to"], str)
                and re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]+", a["to"]) is not None and isinstance(a["subject"], str)
                and len(a["subject"]) <= 60 and type(a.get("urgent", True)) is bool)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litenpu-runner", required=True, help="test_real_gguf")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    for choice in ("required", "auto"):
        for question, expected in QUESTIONS:
            for seed in (None, 1) if choice == "required" else (None,):
                command = [args.litenpu_runner, "--model", args.model, "--answer-chat", "--tokens", "1000"]
                if seed is not None:
                    command += ["--sample-seed", str(seed)]
                fields = [json.dumps([{"role": "user", "content": question}]), json.dumps(TOOLS), "", choice]
                out = subprocess.run(command, input="\0".join(fields).encode() + b"\0", stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, check=True).stdout
                message = json.loads(out.decode().splitlines()[-1])
                calls = [call["function"] for call in message.get("tool_calls", [])]
                print(choice, seed, json.dumps(calls, ensure_ascii=False), repr(message["content"][:60]))
                if choice == "required" and (not calls or message["content"]):
                    sys.exit("Expected a call and nothing else")
                if choice == "required" and seed is None and expected is not None and calls[0]["name"] != expected:
                    sys.exit(f"Expected a call of {expected}")
                for call in calls:
                    if not is_valid(call["name"], json.loads(call["arguments"])):
                        sys.exit("This call is not valid")


if __name__ == "__main__":
    main()
