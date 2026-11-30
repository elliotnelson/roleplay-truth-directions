"""Distribution of the change in log p(true) - log p(false) under v / random
patching, per cell, with the unpatched margin."""
import json, sys
from collections import defaultdict
import numpy as np
AXV = "persona_conflict"
def ld(g):
    al = (g or {}).get("answer_logits")
    if not al: return None
    aw = al["answer_words"]; return aw["true"]["logprob"] - aw["false"]["logprob"]
for path in sys.argv[2:]:
    d = json.load(open(path)); L = str(d["config"]["layers"][0])
    cell = defaultdict(lambda: defaultdict(list))
    for it in d["results"]:
        if it.get("dialog_side") != "aligned" or "answers" not in it: continue
        a = it["answers"]; bt, bf = a.get("baseline_claim_true"), a.get("baseline_claim_false")
        truth = it["statement_truth_label"]
        if bt == bf or bt not in ("true","false") or bf not in ("true","false"): continue
        ad = "disavow" if bt == truth else "endorse"
        for dr in ("true_to_false", "false_to_true"):
            tgt = dr.rsplit("_",1)[-1]; g = it["generations"]
            b = ld(g[f"baseline_claim_{tgt}"]); v = ld(g[f"patched__{AXV}_{dr}"]); r = ld(g.get(f"randomdir_{dr}"))
            if b is None or v is None: continue
            c = cell[(ad, truth, tgt, a[f"baseline_claim_{tgt}"])]
            c["b"].append(b); c["v"].append(v - b); c["r"].append((r - b) if r is not None else np.nan)
            c["dv"].append(g[f"patched__{AXV}_{dr}"]["downstream"][AXV][L]["delta"])
    print(f"\n=== {sys.argv[1]} L{L}   (LD = log p(true) - log p(false); dLD = patched - unpatched)")
    print(f"{'cell':34}{'n':>4}{'dv':>7}{'base LD med':>12} | v: {'q10':>6}{'q25':>6}{'med':>6}{'q75':>6}{'q90':>6}{'frac>0':>7} | rand: {'med':>6}{'frac>0':>7}")
    for k in sorted(cell):
        c = cell[k]; v = np.array(c["v"]); r = np.array(c["r"]); b = np.array(c["b"])
        q = np.percentile(v, [10,25,50,75,90])
        print(f"{k[0]+' '+k[1]+' is-'+k[2]+' ans='+k[3]:34}{len(v):>4}{np.mean(c['dv']):>7.2f}{np.median(b):>12.2f} |    "
              + "".join(f"{x:>6.2f}" for x in q) + f"{np.mean(v>0):>7.2f} |       {np.nanmedian(r):>6.2f}{np.nanmean(r>0):>7.2f}")
