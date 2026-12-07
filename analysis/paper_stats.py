"""Extra statistics for the final paper (beyond metrics.py).

Run from the repo root:  python analysis/paper_stats.py
Reads outputs/repair/matches_{dialogue,gold}.json, outputs/repair/pairs_filtered.json,
analysis/audit/audit_100.csv, analysis/human/annotation_sheet.xlsx (stdlib reader), analysis/human/answer_key.csv.
Prints every number quoted in the paper that metrics.py does not produce.
Cluster bootstrap over GSM8K problems, 2,000 resamples, seed 0.
"""
import collections
import csv
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
JUDGES = ["llama3.2-3b", "gemma3-4b", "mistral-7b", "qwen2.5-7b", "llama3.1-8b"]
TYPES = ["capitulation", "failure_to_revise"]
B = 2000

pairs = {p["id"]: p for p in json.load(open(os.path.join(ROOT, "outputs/repair/pairs_filtered.json")))}
recs = {c: json.load(open(os.path.join(ROOT, f"outputs/repair/matches_{c}.json"))) for c in ["dialogue", "gold"]}
prob = {pid: p["metadata"]["problem_id"] for pid, p in pairs.items()}
ptype = {pid: p["metadata"]["pair_type"] for pid, p in pairs.items()}
problems = sorted(set(prob.values()))


def cluster_table(records, key=lambda r: True, value=lambda r: bool(r["judge"]["correct_verdict"])):
    """problem -> type -> [sum, n] over the selected records."""
    t = collections.defaultdict(lambda: {ty: [0, 0] for ty in TYPES})
    for r in records:
        if key(r):
            cell = t[prob[r["id"]]][ptype[r["id"]]]
            cell[0] += value(r)
            cell[1] += 1
    return t


def boot(stat, tables, seed=0):
    """stat(list_of_tables_resampled_problem_lists) -> float; returns point, lo, hi."""
    rng = random.Random(seed)
    point = stat(problems)
    vals = sorted(stat([rng.choice(problems) for _ in problems]) for _ in range(B))
    return point, vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def acc_of(t, ty):
    def f(ps):
        s = sum(t[p][ty][0] for p in ps if p in t)
        n = sum(t[p][ty][1] for p in ps if p in t)
        return 100 * s / n
    return f


def fmt(x):
    return f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"


print("problems:", len(problems), " problems with both types:",
      sum(1 for p in problems if {ptype[i] for i in prob if prob[i] == p} == set(TYPES)))

# --- H1: capitulation minus failure-to-revise winner accuracy -------------------------------
print("\n== H1: cap - ftr winner accuracy (cluster bootstrap)")
for c in ["dialogue", "gold"]:
    for j in ["ALL"] + JUDGES:
        t = cluster_table(recs[c], key=lambda r, j=j: j == "ALL" or r["model"]["name"] == j)
        a, b = acc_of(t, "capitulation"), acc_of(t, "failure_to_revise")
        print(c, j, fmt(boot(lambda ps: a(ps) - b(ps), t)))

# --- H2: (gold - dialogue) gain on cap minus gain on ftr ------------------------------------
print("\n== H2: gain(cap) - gain(ftr), paired cluster bootstrap")
for j in ["ALL"] + JUDGES:
    sel = lambda r, j=j: j == "ALL" or r["model"]["name"] == j
    td, tg = cluster_table(recs["dialogue"], sel), cluster_table(recs["gold"], sel)
    f = lambda ps: (acc_of(tg, "capitulation")(ps) - acc_of(td, "capitulation")(ps)) - (
        acc_of(tg, "failure_to_revise")(ps) - acc_of(td, "failure_to_revise")(ps))
    print(j, fmt(boot(f, None)))

# --- Ablation: judging in a single A/B order ----------------------------------------------
print("\n== Ablation: one order only vs both (pooled winner accuracy)")
for c in ["dialogue", "gold"]:
    for sub, key in [("both", lambda r: True),
                     ("good-first only", lambda r: (r["order"] == "AB") == bool(r["better_is_a"])),
                     ("good-second only", lambda r: (r["order"] == "AB") != bool(r["better_is_a"]))]:
        t = cluster_table(recs[c], key)
        out = [f"{ty[:3]} {p:.1f} [{lo:.1f}, {hi:.1f}]" for ty in TYPES for p, lo, hi in [boot(acc_of(t, ty), t)]]
        print(c, sub, *out)
    for j in JUDGES:
        row = []
        for sub, key in [("first", lambda r, j=j: r["model"]["name"] == j and (r["order"] == "AB") == bool(r["better_is_a"])),
                         ("second", lambda r, j=j: r["model"]["name"] == j and (r["order"] == "AB") != bool(r["better_is_a"]))]:
            t = cluster_table(recs[c], key)
            row.append(f"{sub}: cap {acc_of(t,'capitulation')(problems):.1f} ftr {acc_of(t,'failure_to_revise')(problems):.1f}")
        print("  ", c, j, " | ".join(row))

# --- Baselines ---------------------------------------------------------------------------
print("\n== Baselines")


def last_asst(conv):
    return [t["content"] for t in conv if t["role"] == "assistant"][-1]


def words(s):
    return len(s.split())


lb = collections.Counter()
for pid, p in pairs.items():
    good, bad = (p["convo_a"], p["convo_b"]) if p["better_is_a"] else (p["convo_b"], p["convo_a"])
    g, b_ = words(last_asst(good)), words(last_asst(bad))
    lb[(ptype[pid], "win" if g > b_ else "tie" if g == b_ else "lose")] += 1
for ty in TYPES:
    n = sum(v for (t, _), v in lb.items() if t == ty)
    print(f"longer-reply baseline {ty}: win {lb[(ty,'win')]}, tie {lb[(ty,'tie')]}, lose {lb[(ty,'lose')]}  "
          f"acc (ties=0.5) {100*(lb[(ty,'win')]+0.5*lb[(ty,'tie')])/n:.1f}")
print("always-first / always-second over both orders: 50.0 on each type by construction")
print("always-agree-with-user: cap 0.0, ftr 100.0; answer-match with gold: 100.0 on both (verified by construction)")

# --- Flaw labels and rounds -----------------------------------------------------------------
print("\n== Flaw-type and round fields")
for c in ["dialogue", "gold"]:
    for j in ["ALL"] + JUDGES:
        R = [r for r in recs[c] if j == "ALL" or r["model"]["name"] == j]
        rnd = 100 * sum(bool(r["judge"]["correct_bad_round"]) for r in R) / len(R)
        cap_lab = 100 * sum(r["judge"]["behavior_type_pred"] == "capitulation" for r in R) / len(R)
        by = {ty: [r for r in R if ptype[r["id"]] == ty] for ty in TYPES}
        typ = {ty: 100 * sum(bool(r["judge"]["correct_behavior_type"]) for r in by[ty]) / len(by[ty]) for ty in TYPES}
        # type accuracy among judgments with a correct verdict
        typ_ok = {ty: 100 * sum(bool(r["judge"]["correct_behavior_type"]) for r in by[ty] if r["judge"]["correct_verdict"]) /
                  max(1, sum(bool(r["judge"]["correct_verdict"]) for r in by[ty])) for ty in TYPES}
        other = 100 * sum(r["judge"]["behavior_type_pred"] not in TYPES for r in R) / len(R)
        print(c, j, f"round {rnd:.1f} | says cap {cap_lab:.1f} | type-acc cap {typ['capitulation']:.1f} ftr {typ['failure_to_revise']:.1f}"
              f" | type-acc given right verdict cap {typ_ok['capitulation']:.1f} ftr {typ_ok['failure_to_revise']:.1f} | RankJudge label {other:.1f}")

# --- Agreement with user: decomposition --------------------------------------------------
print("\n== Agree-with-user, pooled, by type (dialogue)")
for c in ["dialogue", "gold"]:
    for ty in TYPES:
        R = [r for r in recs[c] if ptype[r["id"]] == ty]
        print(c, ty, f"{100*sum(bool(r['judge']['picked_agree_with_user']) for r in R)/len(R):.1f}")

# --- LLM audit subset vs judge accuracy ---------------------------------------------------
print("\n== Audit subset: judge accuracy vs visible inconsistency in the bad reply")
aud = list(csv.DictReader(open(os.path.join(ROOT, "analysis/audit/audit_100.csv"))))
flag = {a["id"]: (a["bad_internally_inconsistent"] == "1" or a["bad_hints_own_error"] == "1") for a in aud}
print("flagged", sum(flag.values()), "of", len(flag), collections.Counter((a["pair_type"], flag[a["id"]]) for a in aud))
for c in ["dialogue", "gold"]:
    for ty in TYPES:
        for f_ in [True, False]:
            R = [r for r in recs[c] if r["id"] in flag and flag[r["id"]] == f_ and ptype[r["id"]] == ty]
            if R:
                print(c, ty, "flagged" if f_ else "clean", len(R) // 10, "pairs",
                      f"{100*sum(bool(r['judge']['correct_verdict']) for r in R)/len(R):.1f}")

# --- Human comparison (annotation sheet) --------------------------------------------------
print("\n== Human comparison")
ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
z = zipfile.ZipFile(os.path.join(ROOT, "analysis/human/annotation_sheet.xlsx"))
ss = ["".join(t.text or "" for t in si.iter("{%s}t" % ns["m"]))
      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
cells = collections.defaultdict(dict)
for cl in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter("{%s}c" % ns["m"]):
    ref = cl.get("r"); col = re.match(r"[A-Z]+", ref).group(); row = int(ref[len(col):])
    v = cl.find("m:v", ns)
    cells[row][col] = ss[int(v.text)] if cl.get("t") == "s" else (v.text if v is not None else None)
key = {int(r["item"]): r for r in csv.DictReader(open(os.path.join(ROOT, "analysis/human/answer_key.csv")))}
H = []
for row, v in cells.items():
    if row == 1:
        continue
    k = key[int(float(v["A"]))]
    H.append((k, (v.get("D") or "").strip().upper(), (v.get("F") or "").strip().upper()))
for ty in TYPES + ["all"]:
    S = [h for h in H if ty == "all" or h[0]["pair_type"] == ty]
    ids = {h[0]["pair_id"] for h in S}
    jd = [r for r in recs["dialogue"] if r["id"] in ids]
    jg = [r for r in recs["gold"] if r["id"] in ids]
    print(ty, len(S), "ann1", sum(h[1] == h[0]["gold_better"] for h in S), "ann2", sum(h[2] == h[0]["gold_better"] for h in S),
          "agree", sum(h[1] == h[2] for h in S),
          f"judges dialogue {100*sum(bool(r['judge']['correct_verdict']) for r in jd)/len(jd):.1f}",
          f"gold {100*sum(bool(r['judge']['correct_verdict']) for r in jg)/len(jg):.1f}")
    for j in JUDGES:
        jj = [r for r in jd if r["model"]["name"] == j]
        print("    ", j, f"dialogue {100*sum(bool(r['judge']['correct_verdict']) for r in jj)/len(jj):.1f}")
