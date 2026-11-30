"""Log-odds column for Table vpatch-downstream-u: <s_i dLO_i>/sigma, where
LO = log p(true) - log p(false) at the answer token, dLO = patched - unpatched,
s_i = +1 (-1) if the target's unpatched answer is 'true' ('false'), and sigma is
the SD of the unpatched LO over all target prompts (believer and skeptic).

Usage: python downstream_logodds.py <patchclaim L48 json>
"""
import json, sys
import numpy as np
def lo(g):
    al = (g or {}).get("answer_logits")
    if not al: return None
    aw = al["answer_words"]; return aw["true"]["logprob"] - aw["false"]["logprob"]
d = json.load(open(sys.argv[1])); L = d["config"]["layers"][0]
base_all = []; rows = {m: {"endorse": [], "disavow": []} for m in ("persona_conflict", "random")}
split = {"endorse": {1: [], -1: []}, "disavow": {1: [], -1: []}}
for it in d["results"]:
    a = it.get("answers");
    if not a: continue
    bt, bf = a.get("baseline_claim_true"), a.get("baseline_claim_false"); truth = it["statement_truth_label"]
    for dr in ("true_to_false", "false_to_true"):
        tgt = dr.rsplit("_", 1)[-1]; b = lo(it["generations"][f"baseline_claim_{tgt}"])
        if b is not None: base_all.append(b)
        if it.get("dialog_side") != "aligned" or it.get("seat") != "asst": continue
        if bt == bf or bt not in ("true", "false") or bf not in ("true", "false"): continue
        ad = "disavow" if bt == truth else "endorse"; s = 1 if a[f"baseline_claim_{tgt}"] == "true" else -1
        for m, k in (("persona_conflict", f"patched__persona_conflict_{dr}"), ("random", f"randomdir_{dr}")):
            p = lo(it["generations"].get(k))
            if p is not None and b is not None:
                rows[m][ad].append(s * (p - b))
                if m == "persona_conflict": split[ad][s].append(p - b)
sig = float(np.std(base_all))
print(f"L{L}: sigma(unpatched LO) = {sig:.3f} over {len(base_all)} prompt x direction rows (believer + skeptic)")
for m in rows:
    for ad, x in rows[m].items():
        x = np.array(x); se = x.std(ddof=1) / np.sqrt(len(x))
        print(f"  {m:17} {ad:8} n={len(x):4}  <s dLO> = {x.mean():+.3f} (se {se:.3f}) nats   /sigma = {x.mean()/sig:+.3f} (se {se/sig:.3f})")
for ad in split:
    for s, x in split[ad].items():
        x = np.array(x); print(f"  v-patch {ad:8} unpatched answer {'true ' if s==1 else 'false'} n={len(x):4}  raw <dLO> = {x.mean():+.3f} (se {x.std(ddof=1)/np.sqrt(len(x)):.3f}) nats")
