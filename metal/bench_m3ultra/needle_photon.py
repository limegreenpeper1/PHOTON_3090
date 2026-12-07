"""Needle-in-a-Haystack retrieval check for a .photon bundle on Apple Silicon Metal."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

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
    parser.add_argument("--context", type=int, default=40000)
    parser.add_argument("--device", choices=("metal", "cpu"), default="metal")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    args = parser.parse_args()

    config = resolve(args.bundle, args.bundle_cache)
    render = chat_template(Path(config["source"]["path"]))
    proc = subprocess.Popen(
        [str(args.worker.resolve()), "serve-internal", str(args.context), str(args.threads), args.device],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        encoding="utf-8", bufsize=1,
    )
    proc.stdin.write(json.dumps(config, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    ready = json.loads(proc.stdout.readline())
    assert ready.get("ready"), f"worker failed to start: {ready}"

    def ask(text):
        req = {
            "prompt": render([{"role": "user", "content": text}]),
            "budget": 48, "stream": False, "temperature": 0, "top_p": 1, "seed": 42,
        }
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        while True:
            r = json.loads(proc.stdout.readline())
            if "tokens" in r:
                return r["text"].strip().replace("\n", " ")
            if "error" in r:
                return "ERR " + r["error"]

    try:
        ok = tot = 0
        for size in (1000, 4000, 16000, 32000):
            reps = size // 35
            for depth in (0.1, 0.5, 0.9):
                code = str(random.randint(10000, 99999))
                body = FILLER * reps
                cut = int(len(body) * depth)
                cut = body.rfind(". ", 0, cut) + 2
                doc = body[:cut] + f"The secret passcode is {code}. " + body[cut:]
                ans = ask(doc + "\nWhat is the secret passcode mentioned in the text above? Answer with the number only.")
                hit = code in ans
                ok += hit
                tot += 1
                print(f"{size // 1000:>3}k depth={depth} expect={code} hit={hit} ans={ans[:60]!r}", flush=True)
        print(f"score {ok}/{tot}")
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
