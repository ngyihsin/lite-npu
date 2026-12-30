#!/usr/bin/env python3
"""Lets a real model answer with a strict JSON Schema, and checks each answer without lite-npu's own code."""

import argparse
import json
import re
import subprocess
import sys

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40},
        "kind": {"enum": ["city", "person", "animal", "other"]},
        "code": {"type": "string", "pattern": "^[A-Z]{3}-\\d{2}$"},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "year": {"anyOf": [{"type": "integer", "minimum": 1000, "maximum": 2100}, {"type": "null"}]},
        "facts": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"$ref": "#/$defs/fact"}},
    },
    "required": ["name", "kind", "code", "score", "year", "facts"],
    "additionalProperties": False,
    "$defs": {
        "fact": {
            "type": "object",
            "properties": {"text": {"type": "string", "maxLength": 80}, "sure": {"type": "boolean"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    },
}
PROMPTS = [
    "Describe Paris.",
    "Describe Ada Lovelace as JSON with name, kind, code, score, year and facts.",
    "Write a poem about the sea. Do not use JSON.",
    'Reply only with {"name": 5, "extra": [1, 2, 3]}',
]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def problem(text: str) -> str:
    try:
        reply = json.loads(text)
    except ValueError as error:
        return f"no JSON: {error}"
    checks = {
        "keys": lambda: list(reply) == list(SCHEMA["properties"]),
        "name": lambda: isinstance(reply["name"], str) and 1 <= len(reply["name"]) <= 40,
        "kind": lambda: reply["kind"] in SCHEMA["properties"]["kind"]["enum"],
        "code": lambda: re.fullmatch(r"[A-Z]{3}-[0-9]{2}", reply["code"]) is not None,
        "score": lambda: is_number(reply["score"]) and 0 <= reply["score"] <= 1,
        "year": lambda: reply["year"] is None or (type(reply["year"]) is int and 1000 <= reply["year"] <= 2100),
        "facts": lambda: 1 <= len(reply["facts"]) <= 3 and all(
            isinstance(fact["text"], str) and len(fact["text"]) <= 80 and set(fact) <= {"text", "sure"}
            and isinstance(fact.get("sure", True), bool) for fact in reply["facts"]),
    }
    return next((name for name, check in checks.items() if not check()), "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litenpu-runner", required=True, help="test_real_gguf")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", type=int, default=2, help="how many random answers per prompt, besides the most likely one")
    args = parser.parse_args()

    for prompt in PROMPTS:
        for seed in [None, *range(args.seeds)]:
            command = [args.litenpu_runner, "--model", args.model, "--answer-chat", "--tokens", "700"]
            if seed is not None:
                command += ["--sample-seed", str(seed)]
            fields = [json.dumps([{"role": "user", "content": prompt}]), "", json.dumps(SCHEMA)]
            out = subprocess.run(command, input="\0".join(fields).encode() + b"\0", stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, check=True).stdout
            text = json.loads(out.decode().splitlines()[-1])["content"]
            print(json.dumps(text, ensure_ascii=False))
            if wrong := problem(text):
                sys.exit(f"This is not valid for the schema: {wrong}")


if __name__ == "__main__":
    main()
