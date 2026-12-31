#!/usr/bin/env python3
"""Compares the embeddings of litenpu_cli with those of llama-server, for all pooling types.

With LITENPU_DISABLE_INT8_ACT=1 and a reference converted to F32, they must be almost equal. Without, both programs round
the activations of quantized models, which changes the first token of some decoders a lot. So this only suits "last" then.

Texts in one batch must also give exactly the same vectors as one after another.
"""

import argparse
import contextlib
import json
import math
import os
import socket
import subprocess
import tempfile
import time
import urllib.request

TEXTS = [
    "What is the capital of China?",
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other.",
    "Schwerkraft zieht Körper an. 重力 🌍",
    "a",
    " ".join(f"Item {i} costs {i * i} dollars." for i in range(1, 25)),
]


def embed_with_litenpu(args, texts, pooling, normalize):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "out.json")
        command = [args.litenpu_cli, "--model", args.model, "--backend", args.backend, "--embedding", "--embd-output", path]
        if pooling:
            command += ["--pooling", pooling]
        if not normalize:
            command.append("--no-normalize")
        for text in texts:
            command += ["--prompt", text]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        with open(path, encoding="utf-8") as f:
            return [item["embedding"] for item in json.load(f)["data"]]


@contextlib.contextmanager
def llama_server(args, options):
    """Runs llama-server with the reference model and yields its address."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{s.getsockname()[1]}"
    command = [os.path.join(args.llama_dir, "llama-server"), "-m", args.reference_model or args.model,
               "--port", base.rsplit(":", 1)[1], "-c", "2048", "-np", "1", "--no-webui", *options]
    env = dict(os.environ, LD_LIBRARY_PATH=args.llama_dir)
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(command, stdout=log, stderr=log, env=env)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"{base}/health", timeout=5).close()
                    break
                except OSError:
                    if server.poll() is not None:
                        break
                    time.sleep(0.5)
            yield base
        except OSError:
            log.seek(0)
            print(log.read().decode(errors="replace")[-3000:])
            raise
        finally:
            server.terminate()
            try:
                server.wait(10)
            except subprocess.TimeoutExpired:
                server.kill()


def embed_with_llama(args, pooling):
    result = []
    with llama_server(args, ["--embedding"] + (["--pooling", pooling] if pooling else [])) as base:
        for text in TEXTS:
            body = json.dumps({"content": text, "embd_normalize": -1}).encode()
            request = urllib.request.Request(f"{base}/embedding", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as reply:
                result.append(json.load(reply)[0]["embedding"])
    return result


def length(v):
    return math.sqrt(math.fsum(x * x for x in v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litenpu-cli", required=True)
    parser.add_argument("--llama-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "hexagon"])
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--poolings", nargs="+", default=["none", "mean", "cls", "last"],
                        help="which to compare; must contain the default one")
    parser.add_argument("--reference-model", help="for llama.cpp, instead of --model")
    parser.add_argument("--default-pooling", required=True, help="what the model file must say")
    args = parser.parse_args()

    ok = True
    vectors = {}
    for pooling in args.poolings:
        ours = vectors[pooling] = embed_with_litenpu(args, TEXTS, pooling, False)
        theirs = embed_with_llama(args, pooling)
        if pooling != "none":
            ours = [[v] for v in ours]
        worst, worst_length = 1.0, 0.0
        for text, a, b in zip(TEXTS, ours, theirs):
            if len(a) != len(b):
                print(f"{pooling}: {len(a)} vectors, but llama.cpp has {len(b)}, for {text!r}")
                ok = False
            for x, y in zip(a, b):
                worst = min(worst, math.fsum(p * q for p, q in zip(x, y)) / (length(x) * length(y)))
                worst_length = max(worst_length, abs(length(x) / length(y) - 1))
        good = worst >= args.min_cosine and worst_length < 0.02
        ok = ok and good
        print(f"{pooling}: lowest cosine similarity {worst:.6f}, lengths differ by up to {100 * worst_length:.2f}%"
              f"{'' if good else '  FAILED'}")

    if embed_with_litenpu(args, TEXTS, "", False) != vectors[args.default_pooling]:
        print(f"The default pooling is not {args.default_pooling}")
        ok = False
    batch = embed_with_litenpu(args, TEXTS, args.default_pooling, True)
    alone = [embed_with_litenpu(args, [text], args.default_pooling, True)[0] for text in TEXTS]
    same = batch == alone
    unit = all(abs(length(v) - 1) < 1e-5 for v in batch)
    print(f"Batch equals one after another: {same}; normalized: {unit}")
    raise SystemExit(0 if ok and same and unit else 1)


if __name__ == "__main__":
    main()
