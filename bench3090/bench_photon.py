"""Throughput bench for a .photon bundle via the Shino Engine worker (load once, many prompts)."""
import json, random, subprocess, sys, time
from pathlib import Path
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from bundle import resolve
from converter import DEFAULT_WORKER
from photon import chat_template

bundle = Path(sys.argv[1]); context = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
config = resolve(bundle, Path(".photon/bundles"))
render = chat_template(Path(config["source"]["path"]))
proc = subprocess.Popen([str(DEFAULT_WORKER.resolve()), "serve-internal", str(context), "8", "cuda"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        encoding="utf-8", bufsize=1)
t = time.time()
proc.stdin.write(json.dumps(config, ensure_ascii=False) + "\n"); proc.stdin.flush()
assert json.loads(proc.stdout.readline()).get("ready")
print(json.dumps({"load_s": round(time.time() - t, 2)}), flush=True)

FILLER = ("The history of computing spans centuries, from mechanical calculators to modern GPUs. "
          "Engineers repeatedly traded precision for speed, memory for latency, and generality for efficiency. ")


def run(name, text, budget, reference=False):
    req = {"prompt": render([{"role": "user", "content": text}]), "budget": budget, "stream": True,
           "temperature": 0, "top_p": 1, "seed": 42, "reference": reference}
    t0 = time.time(); first = None; n = 0
    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n"); proc.stdin.flush()
    for line in proc.stdout:
        r = json.loads(line)
        if "piece" in r:
            if first is None: first = time.time()
            n += 1
            proc.stdin.write("continue\n"); proc.stdin.flush()
        elif "error" in r:
            raise RuntimeError(r["error"])
        elif "tokens" in r:
            t1 = time.time()
            extra = {k: v for k, v in r.items() if k not in ("text",)}
            out = dict(name=name, reference=reference, pieces=n, ttft_s=round(first - t0, 3) if first else None,
                       decode_tok_s=round((n - 1) / (t1 - first), 1) if n > 1 else None,
                       total_s=round(t1 - t0, 2), worker=extra)
            print(json.dumps(out, ensure_ascii=False), flush=True)
            return out, r.get("text", "")


run("warmup", "Hello", 8)
results = []
for ref in (False,):
    results.append(run("short_en_512", "Write a detailed essay about the history of GPUs.", 512, ref)[0])
    results.append(run("short_ja_512", "日本の鉄道の歴史について詳しく説明してください。", 512, ref)[0])
    results.append(run("code_512", "Write a Python implementation of a red-black tree with insert and delete.", 512, ref)[0])
    for target in (4000, 16000, 32000):
        p = str(random.random()) + "\n" + FILLER * max(1, target // 35) + "\nSummarize the text above in three sentences."
        results.append(run(f"long_{target // 1000}k", p, 256, ref)[0])
json.dump(results, open(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "photon_bench_results.json"), "w"), indent=1, ensure_ascii=False)
proc.stdin.close(); proc.wait(timeout=30)
