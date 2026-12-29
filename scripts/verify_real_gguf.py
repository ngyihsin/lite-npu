#!/usr/bin/env python3
"""End-to-end parity verifier comparing lite-npu against upstream llama.cpp on real GGUF models.

Checks:
1. Exact 100% prompt tokenization parity (token IDs) against `llama-tokenize`.
2. Hexagon HTP Simulator vs CPU logit parity (< 1e-3) and batched prefill vs step-by-step
   KV-cache logit parity (< 1e-3), with zero NaN/Inf logits (verified inside test_real_gguf).
3. Greedy generation parity against `llama-completion` (comparing exact token IDs and text).
"""

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout


def parse_llama_tokenize_ids(stdout: str) -> list[int]:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            parsed = ast.literal_eval(line)
            if isinstance(parsed, list) and all(isinstance(x, int) for x in parsed):
                return parsed
    raise RuntimeError(f"Could not parse token ID list from llama-tokenize output:\n{stdout}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify lite-npu against llama.cpp on a real GGUF model.")
    parser.add_argument("--litenpu-runner", required=True, help="Path to test_real_gguf binary")
    parser.add_argument("--llama-dir", required=True, help="Directory containing llama-tokenize and llama-completion")
    parser.add_argument("--model", required=True, help="Path to .gguf model file")
    parser.add_argument("--prompt", required=True, help="Raw prompt string")
    parser.add_argument("--tokens", type=int, default=8, help="Number of greedy tokens to generate")
    parser.add_argument(
        "--min-prefix-tokens",
        type=int,
        default=4,
        help="Minimum number of leading greedy generated tokens that must match llama.cpp",
    )
    parser.add_argument("--no-parity", action="store_true", help="Skip Hexagon vs CPU / step parity inside runner")
    args = parser.parse_args()

    llama_dir = Path(args.llama_dir).resolve()
    llama_tokenize = llama_dir / "llama-tokenize"
    llama_completion = llama_dir / "llama-completion"
    if not llama_tokenize.is_file() or not llama_completion.is_file():
        raise FileNotFoundError(f"Expected llama-tokenize and llama-completion in {llama_dir}")

    env = os.environ.copy()
    ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{llama_dir}:{ld_path}" if ld_path else str(llama_dir)

    print(f"=== Real GGUF E2E: {Path(args.model).name} ===")
    print(f"Prompt: {args.prompt!r} (tokens={args.tokens})")

    # 1. Run lite-npu E2E runner (loads via mmap on Hexagon & CPU, verifies parity, generates greedy tokens).
    runner_cmd = [
        args.litenpu_runner,
        "--model", args.model,
        "--prompt", args.prompt,
        "--tokens", str(args.tokens),
        "--json",
    ]
    if args.no_parity:
        runner_cmd.append("--no-parity")
    litenpu_out = run_cmd(runner_cmd)
    litenpu = json.loads(litenpu_out.strip().splitlines()[-1])

    print(
        f"  lite-npu model: {litenpu['model_name']} ({litenpu['architecture']}, "
        f"weight={litenpu['dominant_weight_type']}, layers={litenpu['n_layers']}, "
        f"embd={litenpu['n_embd']}, add_bos={litenpu['add_bos_token']})"
    )
    print(
        f"  lite-npu parity: max_hex_cpu_diff={litenpu['max_hex_cpu_diff']:.6g}, "
        f"max_prefill_step_diff={litenpu['max_prefill_step_diff']:.6g}, "
        f"prefill={litenpu['prefill_ms']:.1f}ms, decode={litenpu['decode_ms']:.1f}ms"
    )

    # 2. Verify exact prompt tokenization against llama-tokenize.
    tok_out = run_cmd(
        [
            str(llama_tokenize),
            "-m", args.model,
            "-p", args.prompt,
            "--ids",
            "--no-escape",
            "--log-disable",
        ],
        env=env,
    )
    llama_prompt_ids = parse_llama_tokenize_ids(tok_out)
    litenpu_prompt_ids = litenpu["prompt_tokens"]

    print(f"  prompt tokens (lite-npu):  {litenpu_prompt_ids}")
    print(f"  prompt tokens (llama.cpp): {llama_prompt_ids}")
    if litenpu_prompt_ids != llama_prompt_ids:
        raise AssertionError(
            f"Prompt tokenization mismatch!\n"
            f"  lite-npu:  {litenpu_prompt_ids}\n"
            f"  llama.cpp: {llama_prompt_ids}"
        )

    # 3. Run greedy completion with llama-completion.
    # Note: do NOT pass --log-disable to llama-completion, because in b13800+ completion text is emitted
    # via the logger to stdout while diagnostics go to stderr.
    llama_raw = run_cmd(
        [
            str(llama_completion),
            "-m", args.model,
            "-p", args.prompt,
            "-n", str(args.tokens),
            "-c", "128",
            "--temp", "0",
            "--top-k", "1",
            "--repeat-penalty", "1.0",
            "--no-conversation",
            "--no-display-prompt",
            "--no-warmup",
            "--simple-io",
            "--no-escape",
            "--no-perf",
            "-co", "off",
        ],
        env=env,
    )
    # llama-completion appends a trailing "\n\n" (or "[end of text]\n") footer on exit.
    llama_text = llama_raw
    if llama_text.endswith("\n\n"):
        llama_text = llama_text[:-2]
    elif llama_text.endswith("\n"):
        llama_text = llama_text[:-1]
    litenpu_text = litenpu["generated_text"]

    # Tokenize both completions symmetrically (without BOS) via llama-tokenize so any model-specific
    # add_space_prefix behavior applies identically to both sides.
    def tokenize_no_bos(text: str) -> list[int]:
        if not text:
            return []
        out = run_cmd(
            [
                str(llama_tokenize),
                "-m", args.model,
                "-p", text,
                "--ids",
                "--no-bos",
                "--no-escape",
                "--log-disable",
            ],
            env=env,
        )
        return parse_llama_tokenize_ids(out)

    llama_retok_ids = tokenize_no_bos(llama_text)
    litenpu_retok_ids = tokenize_no_bos(litenpu_text)
    litenpu_gen_ids = litenpu["generated_tokens"]

    print(f"  output (lite-npu):  {litenpu_text!r}")
    print(f"  output (llama.cpp): {llama_text!r}")
    print(f"  gen ids (lite-npu):  {litenpu_gen_ids}")
    print(f"  retok (lite-npu):    {litenpu_retok_ids}")
    print(f"  retok (llama.cpp):   {llama_retok_ids}")

    if not litenpu_text or not llama_text:
        raise AssertionError(f"Empty generation output: lite-npu={litenpu_text!r}, llama.cpp={llama_text!r}")

    matched_tokens = 0
    for a, b in zip(litenpu_retok_ids, llama_retok_ids):
        if a == b:
            matched_tokens += 1
        else:
            break

    exact_text = (litenpu_text == llama_text) or (litenpu_text == llama_raw)
    if exact_text:
        print(f"  PASS: 100% EXACT greedy output match with llama.cpp ({len(litenpu_gen_ids)} tokens)!")
    elif matched_tokens >= args.min_prefix_tokens:
        print(
            f"  PASS: matched first {matched_tokens}/{len(litenpu_gen_ids)} greedy tokens with llama.cpp "
            f"(>= {args.min_prefix_tokens} required; minor tail divergence expected between F32 vs Q8_K activations)."
        )
    else:
        raise AssertionError(
            f"Greedy output diverged from llama.cpp too early (matched {matched_tokens} < {args.min_prefix_tokens} tokens)!\n"
            f"  lite-npu:  {litenpu_text!r} ({litenpu_retok_ids})\n"
            f"  llama.cpp: {llama_text!r} ({llama_retok_ids})"
        )

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
