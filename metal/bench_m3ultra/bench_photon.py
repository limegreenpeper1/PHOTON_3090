"""Throughput bench for a .photon bundle via the Shino Engine Metal worker (load once, many prompts)."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bundle import resolve
from converter import DEFAULT_WORKER
from photon import chat_template

FILLER = (
    "The history of computing spans centuries, from mechanical calculators to modern GPUs. "
    "Engineers repeatedly traded precision for speed, memory for latency, and generality for efficiency. "
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("context", nargs="?", type=int, default=40000)
    parser.add_argument("--device", choices=("metal", "cpu"), default="metal")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "photon_bench_results.json")
    args = parser.parse_args()

    config = resolve(args.bundle, args.bundle_cache)
    render = chat_template(Path(config["source"]["path"]))
    proc = subprocess.Popen(
        [str(args.worker.resolve()), "serve-internal", str(args.context), str(args.threads), args.device],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        encoding="utf-8", bufsize=1,
    )
    t = time.time()
    proc.stdin.write(json.dumps(config, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    ready = json.loads(proc.stdout.readline())
    assert ready.get("ready"), f"worker failed to start: {ready}"
    print(json.dumps({"load_s": round(time.time() - t, 2), "device": ready.get("device")}), flush=True)

    def run(name, text, budget, reference=False):
        req = {
            "prompt": render([{"role": "user", "content": text}]),
            "budget": budget, "stream": True,
            "temperature": 0, "top_p": 1, "seed": 42, "reference": reference,
        }
        t0 = time.time()
        first = None
        n = 0
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            r = json.loads(line)
            if "piece" in r:
                if first is None:
                    first = time.time()
                n += 1
                proc.stdin.write("continue\n")
                proc.stdin.flush()
            elif "error" in r:
                raise RuntimeError(r["error"])
            elif "tokens" in r:
                t1 = time.time()
                extra = {k: v for k, v in r.items() if k not in ("text",)}
                out = dict(
                    name=name, reference=reference, pieces=n,
                    ttft_s=round(first - t0, 3) if first else None,
                    decode_tok_s=round((n - 1) / (t1 - first), 1) if n > 1 else None,
                    total_s=round(t1 - t0, 2), worker=extra,
                )
                print(json.dumps(out, ensure_ascii=False), flush=True)
                return out, r.get("text", "")
        raise RuntimeError("worker exited unexpectedly during generation")

    try:
        run("warmup", "Hello", 8)
        results = []
        results.append(run("short_en_512", "Write a detailed essay about the history of GPUs.", 512)[0])
        results.append(run("short_ja_512", "日本の鉄道の歴史について詳しく説明してください。", 512)[0])
        results.append(run("code_512", "Write a Python implementation of a red-black tree with insert and delete.", 512)[0])
        for target in (4000, 16000, 32000):
            p = str(random.random()) + "\n" + FILLER * max(1, target // 35) + "\nSummarize the text above in three sentences."
            results.append(run(f"long_{target // 1000}k", p, 256)[0])
        args.output.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
