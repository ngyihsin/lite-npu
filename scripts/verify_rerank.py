#!/usr/bin/env python3
"""Compares the scores of litenpu_cli --rerank with those of llama-server --reranking.

With LITENPU_DISABLE_INT8_ACT=1 and a reference converted to F32, they must be almost equal. Without, activations are
rounded. Documents in one batch must also give exactly the same scores as one after another.
"""

import argparse
import json
import os
import subprocess
import tempfile
import urllib.request

from verify_embeddings import llama_server

QUERIES = {
    "What is a panda?": [
        "hi",
        "it is a bear",
        "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear, is a bear species endemic to China.",
        "Der Große Panda ist eine Säugetierart. 大熊猫是熊科动物 🐼",
        " ".join(f"Item {i} costs {i * i} dollars." for i in range(1, 25)),
    ],
    "how do I sort a list in python": [
        "Use sorted(items) or items.sort(); both take a key function.",
        "Paris is the capital of France.",
        "def f(x):\n    return x + 1\n",
    ],
}


def score_with_litenpu(args, query, documents):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "out.json")
        command = [args.litenpu_cli, "--model", args.model, "--backend", args.backend, "--rerank", "--prompt", query,
                   "--embd-output", path]
        for document in documents:
            command += ["--document", document]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        with open(path, encoding="utf-8") as f:
            results = json.load(f)["results"]
    scores = [r["relevance_score"] for r in results]
    if scores != sorted(scores, reverse=True):
        raise SystemExit("The results are not sorted")
    return [r["relevance_score"] for r in sorted(results, key=lambda r: r["index"])]


def score_with_llama(base, query, documents):
    body = json.dumps({"query": query, "documents": documents}).encode()
    request = urllib.request.Request(f"{base}/rerank", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        results = json.load(reply)["results"]
    return [r["relevance_score"] for r in sorted(results, key=lambda r: r["index"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litenpu-cli", required=True)
    parser.add_argument("--llama-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference-model", help="for llama.cpp, instead of --model")
    parser.add_argument("--backend", default="cpu", choices=["cpu", "hexagon"])
    parser.add_argument("--max-difference", type=float, required=True, help="of a score")
    args = parser.parse_args()

    ok = True
    worst = 0.0
    with llama_server(args, ["--reranking"]) as base:
        for query, documents in QUERIES.items():
            ours = score_with_litenpu(args, query, documents)
            theirs = score_with_llama(base, query, documents)
            for document, a, b in zip(documents, ours, theirs):
                print(f"  {a:10.5f} {b:10.5f}  {document[:50]!r}")
                worst = max(worst, abs(a - b))
            alone = [score_with_litenpu(args, query, [document])[0] for document in documents]
            if ours != alone:
                print("The scores in a batch are not those of one document after another")
                ok = False
    good = worst <= args.max_difference
    print(f"Largest difference {worst:.6f}{'' if good else '  FAILED'}")
    raise SystemExit(0 if ok and good else 1)


if __name__ == "__main__":
    main()
