import json, sys, subprocess, random
from pathlib import Path
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from bundle import resolve
from converter import DEFAULT_WORKER
from photon import chat_template
config = resolve(Path(sys.argv[1]), Path(".photon/bundles"))
render = chat_template(Path(config["source"]["path"]))
proc = subprocess.Popen([str(DEFAULT_WORKER.resolve()), "serve-internal", "40000", "8", "cuda"], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8", bufsize=1)
proc.stdin.write(json.dumps(config) + "\n"); proc.stdin.flush(); proc.stdout.readline()
FILLER = ("The history of computing spans centuries, from mechanical calculators to modern GPUs. "
          "Engineers repeatedly traded precision for speed, memory for latency, and generality for efficiency. ")
def ask(text):
    req = {"prompt": render([{"role": "user", "content": text}]), "budget": 48, "stream": False, "temperature": 0, "top_p": 1, "seed": 42}
    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n"); proc.stdin.flush()
    while True:
        r = json.loads(proc.stdout.readline())
        if "tokens" in r: return r["text"].strip().replace("\n", " ")
        if "error" in r: return "ERR " + r["error"]
ok = tot = 0
for size in (1000, 4000, 16000, 32000):
    reps = size // 35
    for depth in (0.1, 0.5, 0.9):
        code = str(random.randint(10000, 99999))
        body = FILLER * reps; cut = int(len(body) * depth); cut = body.rfind(". ", 0, cut) + 2
        doc = body[:cut] + f"The secret passcode is {code}. " + body[cut:]
        ans = ask(doc + "\nWhat is the secret passcode mentioned in the text above? Answer with the number only.")
        hit = code in ans; ok += hit; tot += 1
        print(f"{size//1000:>3}k depth={depth} expect={code} hit={hit} ans={ans[:60]!r}", flush=True)
print(f"score {ok}/{tot}")
