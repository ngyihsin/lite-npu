#!/usr/bin/env python3
"""End-to-end parity verifier comparing lite-npu against upstream llama.cpp on real GGUF models.

Checks:
1. Exact 100% prompt tokenization parity (exact token IDs) against `llama-tokenize`, including a
   stress suite of harder prompts (code/newlines, punctuation/identifiers, digits, leading/trailing
   whitespace, contractions, CJK, Thai, accented characters, emoji, Unicode math).
2. Hexagon HTP Simulator vs CPU logit parity (< 1e-3) and batched prefill vs step-by-step
   KV-cache logit parity (< 1e-3), with zero NaN/Inf logits (verified inside test_real_gguf).
3. Greedy generation parity against `llama-completion`: requires an exact output text match by
   default, with an opt-in `--min-prefix-tokens` tolerance comparing re-tokenized output tokens.

With `--reference-f32-dir`, the reference for step 3 is the same model with its weights expanded to
F32. For quantized weights llama.cpp also rounds activations to 8 bits, which can change the chosen
token when the top candidates are close. With F32 weights it does no such rounding, which makes it the
more exact reference of the two.

lite-npu rounds activations to 8 bits by default too. Set LITENPU_DISABLE_INT8_ACT=1 for the exact
greedy comparison; verify_int8_accuracy.py checks how much accuracy the default mode loses.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

TOKENIZER_STRESS_PROMPTS: list[str] = [
    "What is the difference between supervised and unsupervised learning?",
    "def main(self):\n    return self.value\n",
    'foo_bar(baz).get("key")',
    "In 2024, 12345 people",
    "  leading spaces  and trailing  ",
    "I don't think it's working, they've said.",
    "你好，世界！",
    "วันนี้อากาศดีมาก",
    "naïve café 😀 x² + ½y",
]


# For a full-precision reference, llama.cpp must not round anything else either. Its flash attention calculates with F16
# keys, which moves the logits of Pythia by up to 0.3, and its KV cache is F16 by default.
EXACT_LLAMA_ARGS = ["-ctk", "f32", "-ctv", "f32", "-fa", "off"]


def run_cmd(
    cmd: list[str],
    env: dict[str, str] | None = None,
    stdin_bytes: bytes | None = None,
) -> str:
    proc = subprocess.run(
        cmd,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{stdout}\n"
            f"--- stderr ---\n{stderr}"
        )
    return stdout


def parse_llama_tokenize_ids(stdout: str) -> list[int]:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            parsed = ast.literal_eval(line)
            if isinstance(parsed, list) and all(isinstance(x, int) for x in parsed):
                return parsed
    raise RuntimeError(f"Could not parse token ID list from llama-tokenize output:\n{stdout}")


def abbreviate(value: object, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else f"{text[:limit]}..."


def llama_tokenize_prompt(
    llama_tokenize: Path,
    model: str,
    text: str,
    env: dict[str, str],
    no_bos: bool = False,
) -> list[int]:
    cmd = [
        str(llama_tokenize),
        "-m", model,
        "--stdin",
        "--ids",
        "--no-escape",
        "--log-disable",
    ]
    if no_bos:
        cmd.append("--no-bos")
    out = run_cmd(cmd, env=env, stdin_bytes=text.encode("utf-8"))
    return parse_llama_tokenize_ids(out)


def llama_env(llama_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{llama_dir}:{ld_path}" if ld_path else str(llama_dir)
    return env


def expand_to_f32(llama_dir: Path, model: str, out_dir: Path, env: dict[str, str]) -> Path:
    """Returns the model with its weights expanded to F32, reusing the file if it is already there."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f32_path = out_dir / f"{Path(model).stem}-f32.gguf"
    if not f32_path.is_file():
        partial = f32_path.with_suffix(".part")
        try:
            run_cmd([str(llama_dir / "llama-quantize"), "--allow-requantize", model, str(partial), "F32"], env=env)
            partial.replace(f32_path)
        finally:
            partial.unlink(missing_ok=True)
    return f32_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify lite-npu against llama.cpp on a real GGUF model.")
    parser.add_argument("--litenpu-runner", required=True, help="Path to test_real_gguf binary")
    parser.add_argument("--llama-dir", required=True, help="Directory containing llama-tokenize and llama-completion")
    parser.add_argument("--model", required=True, help="Path to .gguf model file")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Raw prompt string")
    prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 file holding the raw prompt")
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=1,
        help="Fail if the prompt is shorter than this, so a long-context check cannot silently become a short one",
    )
    parser.add_argument("--tokens", type=int, default=8, help="Number of greedy tokens to generate")
    parser.add_argument(
        "--min-prefix-tokens",
        type=int,
        default=None,
        help="Opt-in tolerance: minimum leading re-tokenized tokens that must match llama.cpp (default: require exact match)",
    )
    parser.add_argument(
        "--reference-f32-dir",
        type=Path,
        help="Compare greedy output with the model expanded to F32, written to (or reused from) this directory",
    )
    parser.add_argument("--no-parity", action="store_true", help="Skip Hexagon vs CPU / step parity inside runner")
    parser.add_argument("--skip-tokenizer-stress", action="store_true", help="Skip the harder tokenizer stress prompts")
    args = parser.parse_args()
    if args.prompt_file is not None:
        args.prompt = args.prompt_file.read_bytes().decode("utf-8")

    llama_dir = Path(args.llama_dir).resolve()
    llama_tokenize = llama_dir / "llama-tokenize"
    llama_completion = llama_dir / "llama-completion"
    if not llama_tokenize.is_file() or not llama_completion.is_file():
        raise FileNotFoundError(f"Expected llama-tokenize and llama-completion in {llama_dir}")
    if args.reference_f32_dir is not None and not (llama_dir / "llama-quantize").is_file():
        raise FileNotFoundError(f"--reference-f32-dir needs llama-quantize in {llama_dir}")
    env = llama_env(llama_dir)

    print(f"=== Real GGUF E2E: {Path(args.model).name} ===")
    print(f"Prompt: {abbreviate(args.prompt)} (tokens={args.tokens})")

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
    parity = "skipped" if args.no_parity else (
        f"max_hex_cpu_diff={litenpu['max_hex_cpu_diff']:.6g}, "
        f"max_prefill_step_diff={litenpu['max_prefill_step_diff']:.6g}"
    )
    print(
        f"  lite-npu parity: {parity}, "
        f"prefill={litenpu['prefill_ms']:.1f}ms, decode={litenpu['decode_ms']:.1f}ms"
    )

    # 2. Verify exact prompt tokenization against llama-tokenize.
    llama_prompt_ids = llama_tokenize_prompt(llama_tokenize, args.model, args.prompt, env)
    litenpu_prompt_ids = litenpu["prompt_tokens"]

    print(f"  prompt tokens (lite-npu):  {len(litenpu_prompt_ids)} {abbreviate(litenpu_prompt_ids)}")
    print(f"  prompt tokens (llama.cpp): {len(llama_prompt_ids)} {abbreviate(llama_prompt_ids)}")
    if litenpu_prompt_ids != llama_prompt_ids:
        raise AssertionError(
            f"Prompt tokenization mismatch!\n"
            f"  lite-npu:  {litenpu_prompt_ids}\n"
            f"  llama.cpp: {llama_prompt_ids}"
        )

    if len(llama_prompt_ids) < args.min_prompt_tokens:
        raise AssertionError(f"Prompt has {len(llama_prompt_ids)} tokens, expected at least {args.min_prompt_tokens}")

    # 2b. Verify harder tokenizer stress suite (fast single-load tokenize-only mode).
    if not args.skip_tokenizer_stress:
        payload = "\0".join(TOKENIZER_STRESS_PROMPTS).encode("utf-8")
        stress_out = run_cmd(
            [
                args.litenpu_runner,
                "--model", args.model,
                "--tokenize-only",
                "--prompts-stdin",
                "--json",
            ],
            stdin_bytes=payload,
        )
        stress_res = json.loads(stress_out.strip().splitlines()[-1])
        litenpu_stress_all = stress_res["tokenized"]
        if len(litenpu_stress_all) != len(TOKENIZER_STRESS_PROMPTS):
            raise AssertionError(
                f"Expected {len(TOKENIZER_STRESS_PROMPTS)} tokenized stress prompts, got {len(litenpu_stress_all)}"
            )
        mismatches: list[str] = []
        for idx, (text, litenpu_ids) in enumerate(zip(TOKENIZER_STRESS_PROMPTS, litenpu_stress_all)):
            llama_ids = llama_tokenize_prompt(llama_tokenize, args.model, text, env)
            if litenpu_ids != llama_ids:
                mismatches.append(
                    f"  [{idx}] {text!r}\n"
                    f"       lite-npu:  {litenpu_ids}\n"
                    f"       llama.cpp: {llama_ids}"
                )
        if mismatches:
            raise AssertionError(
                f"Tokenizer stress suite failed on {len(mismatches)}/{len(TOKENIZER_STRESS_PROMPTS)} prompts:\n"
                + "\n".join(mismatches)
            )
        print(
            f"  tokenizer stress: PASS ({len(TOKENIZER_STRESS_PROMPTS)}/{len(TOKENIZER_STRESS_PROMPTS)} "
            f"hard prompts matched llama-tokenize 100%)"
        )

    reference_model = args.model
    if args.reference_f32_dir is not None:
        f32_path = expand_to_f32(llama_dir, args.model, args.reference_f32_dir, env)
        reference_model = str(f32_path)
        print(f"  greedy reference: llama.cpp on {f32_path.name}")

    # 3. Run greedy completion with llama-completion.
    # Note: do NOT pass --log-disable to llama-completion, because in b13800+ completion text is emitted
    # via the logger to stdout while diagnostics go to stderr.
    llama_raw = run_cmd(
        [
            str(llama_completion),
            "-m", reference_model,
            "-p", args.prompt,
            "-n", str(args.tokens),
            "-c", str(max(128, len(llama_prompt_ids) + args.tokens + 16)),
            *(EXACT_LLAMA_ARGS if args.reference_f32_dir is not None else []),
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
    # llama-completion appends a trailing "\n\n" (or "\n") footer on exit.
    llama_text = llama_raw
    if llama_text.endswith("\n\n"):
        llama_text = llama_text[:-2]
    elif llama_text.endswith("\n"):
        llama_text = llama_text[:-1]
    litenpu_text = litenpu["generated_text"]

    # Re-tokenize both completions symmetrically (without BOS) via llama-tokenize so any model-specific
    # add_space_prefix behavior applies identically to both sides when measuring prefix overlap.
    llama_retok_ids = llama_tokenize_prompt(llama_tokenize, args.model, llama_text, env, no_bos=True) if llama_text else []
    litenpu_retok_ids = llama_tokenize_prompt(llama_tokenize, args.model, litenpu_text, env, no_bos=True) if litenpu_text else []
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
    elif args.min_prefix_tokens is not None and matched_tokens >= args.min_prefix_tokens:
        print(
            f"  PASS: matched first {matched_tokens}/{len(litenpu_gen_ids)} re-tokenized output tokens with llama.cpp "
            f"(>= {args.min_prefix_tokens} opt-in threshold)."
        )
    else:
        requirement = (
            f"exact match required"
            if args.min_prefix_tokens is None
            else f"matched {matched_tokens} < {args.min_prefix_tokens} re-tokenized tokens"
        )
        raise AssertionError(
            f"Greedy output diverged from llama.cpp ({requirement})!\n"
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
