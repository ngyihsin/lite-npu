#!/usr/bin/env python3
"""Checks how much accuracy int8 activations and smaller KV caches cost on a real GGUF model.

lite-npu and llama.cpp both evaluate the same tokens with the quantized model. Each is compared with
llama.cpp running the same weights expanded to F32, which rounds nothing. The error is the mean absolute
difference in log-probability over the reference's five most likely tokens at each position, and
lite-npu's error must not be larger than llama.cpp's own, except by --margin. --kv-types repeats this with both programs
using a smaller KV cache.
"""

import argparse
import array
import contextlib
import json
import math
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from verify_real_gguf import EXACT_LLAMA_ARGS, expand_to_f32, llama_env, llama_tokenize_prompt, run_cmd

TOP_N = 5
SERVER_START_TIMEOUT_S = 180.0
# Ignore any configured proxy: the server runs on this machine.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextlib.contextmanager
def llama_server(
    llama_dir: Path, model: str, n_ctx: int, env: dict[str, str], extra_args: list[str] | None = None
) -> Iterator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            [str(llama_dir / "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port),
             "-c", str(n_ctx), "-np", "1", "--no-warmup", *(extra_args or [])],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + SERVER_START_TIMEOUT_S
            while True:
                try:
                    with OPENER.open(f"{url}/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                if proc.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    tail = log.read().decode("utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"llama-server did not start for {model}:\n{tail}")
                time.sleep(0.25)
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def llama_logprobs(url: str, ids: list[int], n_last: int, n_probs: int) -> list[dict[int, float]]:
    """Log-probabilities of the most likely next tokens after each of the last n_last tokens."""
    rows = []
    for end in range(len(ids) - n_last + 1, len(ids) + 1):
        body = {"prompt": ids[:end], "n_predict": 1, "n_probs": n_probs, "temperature": 0, "cache_prompt": True}
        req = urllib.request.Request(f"{url}/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with OPENER.open(req, timeout=300) as r:
            top = json.load(r)["completion_probabilities"][0]["top_logprobs"]
        rows.append({t["id"]: t["logprob"] for t in top})
    return rows


def litenpu_logprobs(
    runner: str, model: str, ids: list[int], wanted: list[list[int]], kv_type: str = "F32"
) -> list[dict[int, float]]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "logits.bin"
        run_cmd([runner, "--model", model, "--logits-out", str(path), "--last", str(len(wanted)),
                 "--kv-type", kv_type],
                stdin_bytes=" ".join(map(str, ids)).encode())
        logits = array.array("f", path.read_bytes())
    n_vocab, rest = divmod(len(logits), len(wanted))
    if rest != 0:
        raise RuntimeError(f"Unexpected logits size {len(logits)}")
    rows = []
    for i, tokens in enumerate(wanted):
        row = logits[i * n_vocab:(i + 1) * n_vocab]
        top = max(row)
        log_sum = top + math.log(math.fsum(math.exp(x - top) for x in row))
        rows.append({t: row[t] - log_sum for t in tokens} | {max(range(n_vocab), key=row.__getitem__): top - log_sum})
    return rows


def compare(name: str, got: list[dict[int, float]], ref: list[dict[int, float]]) -> float:
    diffs = []
    same_top = 0
    for g, r in zip(got, ref, strict=True):
        ranked = sorted(r, key=r.__getitem__, reverse=True)
        same_top += max(g, key=g.__getitem__) == ranked[0]
        missing = [t for t in ranked[:TOP_N] if t not in g]
        if missing:
            raise AssertionError(f"{name}: tokens {missing} are not among its candidates")
        diffs += [abs(g[t] - r[t]) for t in ranked[:TOP_N]]
    mean = math.fsum(diffs) / len(diffs)
    if not math.isfinite(mean):
        raise AssertionError(f"{name}: non-finite log-probabilities")
    print(f"  {name:22s} mean error {mean:.4f}, max {max(diffs):.4f}, same top token {same_top}/{len(ref)}")
    return mean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--litenpu-runner", required=True, help="Path to test_real_gguf binary")
    parser.add_argument("--llama-dir", type=Path, required=True, help="Directory containing the llama.cpp tools")
    parser.add_argument("--model", required=True, help="Path to a quantized .gguf model")
    parser.add_argument("--prompt-file", type=Path, required=True, help="UTF-8 text to evaluate")
    parser.add_argument("--reference-f32-dir", type=Path, required=True, help="Where to write or reuse the F32 model")
    parser.add_argument("--positions", type=int, default=40, help="How many of the last positions to compare")
    parser.add_argument("--kv-types", nargs="*", default=[], choices=["F16", "Q8_0", "Q4_0"],
                        help="Also compare with these KV cache types")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="How much larger lite-npu's error may be, as a part of llama.cpp's. Only for models "
                             "where both round alike, so that which of the two is closer is chance")
    args = parser.parse_args()

    llama_dir = args.llama_dir.resolve()
    for tool in ("llama-tokenize", "llama-quantize", "llama-server"):
        if not (llama_dir / tool).is_file():
            raise FileNotFoundError(f"Expected {tool} in {llama_dir}")
    env = llama_env(llama_dir)
    text = args.prompt_file.read_bytes().decode("utf-8")
    ids = llama_tokenize_prompt(llama_dir / "llama-tokenize", args.model, text, env)
    if not 0 < args.positions <= len(ids):
        raise ValueError(f"--positions must be between 1 and the prompt length ({len(ids)})")

    print(f"=== Int8 activation accuracy: {Path(args.model).name} ({args.positions} positions) ===")
    f32_model = str(expand_to_f32(llama_dir, args.model, args.reference_f32_dir, env))
    n_ctx = len(ids) + 16
    with llama_server(llama_dir, f32_model, n_ctx, env, EXACT_LLAMA_ARGS) as url:
        ref = llama_logprobs(url, ids, args.positions, TOP_N)
    # The first round uses each program's default KV cache type: F32 in lite-npu, F16 in llama.cpp.
    for kv_type in ["", *args.kv_types]:
        cache_args = ["-ctk", kv_type.lower(), "-ctv", kv_type.lower(), "-fa", "on"] if kv_type else []
        with llama_server(llama_dir, args.model, n_ctx, env, cache_args) as url:
            # Ask for more candidates, so that the reference's top tokens are still among them.
            llama = llama_logprobs(url, ids, args.positions, 100)
        lite = litenpu_logprobs(args.litenpu_runner, args.model, ids, [list(r) for r in ref], kv_type or "F32")

        label = f"{kv_type} cache" if kv_type else "quantized"
        llama_error = compare(f"llama.cpp, {label}", llama, ref)
        lite_error = compare(f"lite-npu, {label}", lite, ref)
        if lite_error > llama_error * (1.0 + args.margin):
            raise AssertionError(f"{label}: lite-npu's error {lite_error:.4f} is larger than llama.cpp's {llama_error:.4f}")
    print("  PASS: lite-npu is at least as accurate as llama.cpp" + (f" within {args.margin:.0%}" if args.margin else ""))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
