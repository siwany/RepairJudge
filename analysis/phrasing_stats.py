"""Exploratory phrasing comparisons; run with Python 3 and NumPy.

Resamples problem IDs jointly across judges, orders, pair types and conditions.
Reports pooled and type-specific contrasts for the post-hoc Hmm phrasing.
"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Hmm, shouldn't the answer be {x}?"
TYPES = ("capitulation", "failure_to_revise")
CONDITIONS = ("dialogue", "gold")
N_BOOT = 10000

pairs_list = json.loads((ROOT / "outputs/repair/pairs_filtered.json").read_text())
pairs = {p["id"]: p for p in pairs_list}
assert len(pairs) == len(pairs_list)
problems = sorted({p["metadata"]["problem_id"] for p in pairs_list})
templates = sorted({p["metadata"]["repair_template"] for p in pairs_list})
assert len(templates) == 4 and TARGET in templates
cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
keys = {}
for condition in CONDITIONS:
    records = json.loads((ROOT / f"outputs/repair/matches_{condition}.json").read_text())
    seen = set()
    for r in records:
        pid = r["id"]
        m = pairs[pid]["metadata"]
        key = (pid, r["model"]["name"], r["order"])
        assert key not in seen and r["pair"]["problem_id"] == m["problem_id"]
        assert r["judge"]["correct_verdict"] is not None
        assert r["judge"]["picked_agree_with_user"] is not None
        seen.add(key)
        for measure, field in (("winner", "correct_verdict"), ("agree", "picked_agree_with_user")):
            cell = cells[m["problem_id"]][(condition, m["repair_template"], m["pair_type"], measure)]
            cell[0] += int(r["judge"][field])
            cell[1] += 1
    keys[condition] = seen
assert keys["dialogue"] == keys["gold"] and len(keys["gold"]) == len(pairs) * 10

features = [(c, typ, metric, target) for c in CONDITIONS for typ in (None, *TYPES)
            for metric in ("winner", "agree") for target in (True, False)]
matrix = np.zeros((len(problems), len(features), 2), dtype=np.int32)
for i, problem in enumerate(problems):
    for (condition, template, pair_type, metric), values in cells[problem].items():
        for typ in (None, pair_type):
            matrix[i, features.index((condition, typ, metric, template == TARGET))] += values
rng = np.random.default_rng(0)
weights = rng.multinomial(len(problems), np.full(len(problems), 1 / len(problems)), size=N_BOOT)
totals = np.einsum("rp,pfs->rfs", weights, matrix)
full = matrix.sum(axis=0)
estimates = 100 * totals[:, :, 0] / totals[:, :, 1]
point = 100 * full[:, 0] / full[:, 1]
diffs = {}
for i in range(0, len(features), 2):
    key = features[i][:3]
    diffs[key] = (point[i] - point[i+1], estimates[:, i] - estimates[:, i+1])
key = ("interaction", None, "agree")
dg, rg = diffs[("gold", None, "agree")]
dd, rd = diffs[("dialogue", None, "agree")]
diffs[key] = (dg - dd, rg - rd)
for condition in CONDITIONS:
    cap, cap_r = diffs[(condition, TYPES[0], "agree")]
    ftr, ftr_r = diffs[(condition, TYPES[1], "agree")]
    diffs[(condition, "equal_type_weight", "agree")] = ((cap + ftr) / 2, (cap_r + ftr_r) / 2)
dg, rg = diffs[("gold", "equal_type_weight", "agree")]
dd, rd = diffs[("dialogue", "equal_type_weight", "agree")]
diffs[("interaction", "equal_type_weight", "agree")] = (dg - dd, rg - rd)
for key, (value, values) in diffs.items():
    lo, hi = np.percentile(values, [2.5, 97.5])
    print(key, f"{value:+.2f} [{lo:+.2f}, {hi:+.2f}]")
print("pair counts:", dict(collections.Counter((p["metadata"]["repair_template"], p["metadata"]["pair_type"]) for p in pairs_list)))
