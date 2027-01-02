#!/usr/bin/env python3
"""Compares lite-npu's tokens with those of llama.cpp for a directory of vocabularies.

The directory holds the vocabularies in llama.cpp's models directory, most with an .inp and an .out file. Every vocabulary
is compared on those texts, and on a long text that llama-tokenize encodes here, with and without control tokens. The
special tokens and those that end a reply have to be the same too.
"""

import argparse
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTROL = ["<s>", "</s>", "<unk>", "<|endoftext|>", "<|begin_of_text|>", "<|eot_id|>", "<|im_start|>", "<|im_end|>",
           "<|user|>", "<|assistant|>", "<|end|>", "<|START_OF_TURN_TOKEN|>", "<fim_prefix>", "<file_sep>", "<think>",
           "[SEP]", "[MASK]", "<bos>", "<turn|>", "<mask>", "<pad>", "<extra_id_0>"]
PIECES = ["'s", "'LL", "'", " ", "  ", "     ", "\n", "\n\n", "\r\n", "\t", "\u00a0", "\u3000", "hello", "World", "HTTPServer",
          "iPhone", "e\u0301", "\u4e2d\u6587", "\u3042\u30a2", "\uac00\ub098", "12", "1234567", "\u00bd", "\u0e55", ".",
          ", ", "!?", "//", "_", "+=", "`", "$", "\u3002", "\u2026", "\u201cq\u201d", "\U0001f680", "\u200d", "\u0e01\u0e48",
          "\u0915\u094d\u0937", "(", "[", "\\", "-", "^", "|", "\u0416\u0438", "\u0627\u0644", "na\u00efve"]


# llama.cpp takes any token that ends a turn if there are several, so these are fixed.
END_OF_TURN = {"ggml-vocab-qwen2": 151645, "ggml-vocab-llama-bpe": 128009, "ggml-vocab-phi-3": 32007,
               "ggml-vocab-deepseek-coder": 32014, "ggml-vocab-gemma-4": 106}


def long_text(control: bool) -> str:
    """Files of this repository, then random mixtures of pieces and characters."""
    rng = random.Random(13)
    parts = [(ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "src/llm/pre_tokenizer.cpp")]
    for _ in range(20000):
        if control and rng.random() < 0.1:
            parts.append(rng.choice(CONTROL))
        elif rng.random() < 0.1:
            parts.append(chr(rng.choice([rng.randrange(0x20, 0x3000), rng.randrange(0x20, 0xD800),
                                         rng.randrange(0x10000, 0x20000)])))
        else:
            parts.append(rng.choice(PIECES))
    return "".join(parts)


def special_tokens_match(args: argparse.Namespace, vocabulary: pathlib.Path) -> bool:
    log = subprocess.run([args.llama_tokenize, "-m", vocabulary, "-p", "x", "--log-verbosity", "4"], check=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode(errors="replace")
    expected = set(re.findall(r": (BOS|EOS|SEP|PAD|FIM PRE|FIM SUF|FIM MID|FIM REP|FIM SEP|EOG) token += (\d+) ", log))
    out = subprocess.run([args.test_tokenizer, "--special", vocabulary], check=True, stdout=subprocess.PIPE, text=True)
    found = {tuple(line.rsplit(" ", 1)) for line in out.stdout.splitlines()}
    end_of_turn = END_OF_TURN.get(vocabulary.stem)
    if end_of_turn is not None and ("EOT", str(end_of_turn)) not in found:
        print(f"{vocabulary}: the token that ends a turn is not {end_of_turn}")
        return False
    found = {pair for pair in found if pair[0] != "EOT"}
    # BERT ends texts with its separator. If the file does not say so, only lite-npu also calls that the end token.
    if not any(name == "EOS" for name, _ in expected):
        separators = {token for name, token in expected if name == "SEP"}
        found = {pair for pair in found if pair[0] not in ("EOS", "EOG") or pair[1] not in separators}
    if not expected or found != expected:
        print(f"{vocabulary}: only in lite-npu: {sorted(found - expected)}, only in llama.cpp: {sorted(expected - found)}")
        return False
    print(f"{vocabulary}: {len(found)} special tokens are the same", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocabularies", type=pathlib.Path, required=True)
    parser.add_argument("--llama-tokenize", required=True)
    parser.add_argument("--test-tokenizer", required=True)
    args = parser.parse_args()

    vocabularies = sorted(args.vocabularies.glob("*.gguf"))
    if not vocabularies:
        sys.exit(f"no vocabularies in {args.vocabularies}")
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        text_file, ids_file = pathlib.Path(tmp, "text"), pathlib.Path(tmp, "ids")
        for vocabulary in vocabularies:
            failed += not special_tokens_match(args, vocabulary)
            if pathlib.Path(f"{vocabulary}.inp").exists():
                failed += subprocess.run([args.test_tokenizer, vocabulary, f"{vocabulary}.inp", f"{vocabulary}.out"]).returncode
            for control in (False, True):
                text_file.write_bytes(long_text(control).encode())
                command = [args.llama_tokenize, "-m", vocabulary, "-f", text_file, "--ids", "--no-bos", "--no-escape",
                           "--log-disable"] + ([] if control else ["--no-parse-special"])
                out = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                ids = json.loads(out.stdout.strip().splitlines()[-1])
                ids_file.write_text(" ".join(map(str, ids)) + "\n")
                print(f"{len(ids)} tokens of llama.cpp, {'with' if control else 'without'} control tokens:", flush=True)
                failed += subprocess.run([args.test_tokenizer, vocabulary, text_file, ids_file]
                                         + (["--control"] if control else [])).returncode
    print("Failed" if failed else "All tokens are identical")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
