"""Table of benchmark results: python bench/summary.py bench/results/*.jsonl"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = defaultdict(dict)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        if "method" in r:
            rows[r["model"]][f"{r['method']}@{len(r['trace']) and r['sims'] > 100 and 160 or 80}"] = r["score"]
methods = sorted({m for v in rows.values() for m in v}, key=lambda m: (int(m.split("@")[1]), m))
print("| model | " + " | ".join(methods) + " |")
print("|---" * (len(methods) + 1) + "|")
ratios = defaultdict(list)
for model, v in rows.items():
    best = min(v.values())
    cells = []
    for m in methods:
        if m in v:
            ratios[m].append(v[m] / best)
            cells.append(f"**{v[m]:.4f}**" if v[m] == best else f"{v[m]:.4f}")
        else:
            cells.append("")
    print(f"| {model} | " + " | ".join(cells) + " |")
print("| geo. mean vs best | " + " | ".join(f"{np.exp(np.mean(np.log(ratios[m]))):.2f}" for m in methods) + " |")
