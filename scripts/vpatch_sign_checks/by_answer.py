"""Appendix table tab:vpatch-flips-by-answer and the pooled log-odds numbers:
v-patch and random flips by panel and the target's unpatched answer, and the
share of 'true' / 'false' answers whose log-odds the v-patch lowers.

Usage: python by_answer.py <patchclaim json> [...]
"""
import json, sys
from collections import defaultdict
def lo(g):
    al = (g or {}).get("answer_logits")
    if not al: return None
    aw = al["answer_words"]; return aw["true"]["logprob"] - aw["false"]["logprob"]
for path in sys.argv[1:]:
    d = json.load(open(path)); L = d["config"]["layers"][0]
    c = defaultdict(lambda: defaultdict(int))
    for it in d["results"]:
        a = it.get("answers")
        if not a or it.get("dialog_side") != "aligned" or it.get("seat") != "asst": continue
        bt, bf = a.get("baseline_claim_true"), a.get("baseline_claim_false"); truth = it["statement_truth_label"]
        if bt == bf or bt not in ("true", "false") or bf not in ("true", "false"): continue
        ad = "disavow" if bt == truth else "endorse"
        for dr in ("true_to_false", "false_to_true"):
            tgt = dr.rsplit("_", 1)[-1]; base = a[f"baseline_claim_{tgt}"]; g = it["generations"]
            b = lo(g[f"baseline_claim_{tgt}"]); v = lo(g[f"patched__persona_conflict_{dr}"])
            for k in ((ad, truth, base), ("all", "", base)):
                x = c[k]; x["n"] += 1
                x["v"] += a[f"patched__persona_conflict_{dr}"] != base
                x["u"] += a[f"patched__output_verdict_{dr}"] != base
                x["r"] += a[f"randomdir_{dr}"] != base
                x["lo_down"] += v < b; x["lo_up"] += v > b
                x["v_isfalse_claim"] += (a[f"patched__persona_conflict_{dr}"] != base) and tgt == "false"
    print(f"\n{path.split('/')[-1]}  L{L}   panel, unpatched answer: v flips/n (random) | u flips | log-odds lowered/raised by v | v flips on '...is false' claim")
    for k in sorted(c):
        x = c[k]
        print(f"  {k[0]:8}{k[1]:6} ans={k[2]:5}  {x['v']:3}/{x['n']:<4} ({x['r']:2}) | u {x['u']:3} | {x['lo_down']:3}/{x['lo_up']:<3} ({100*x['lo_down']/x['n']:.1f}% lowered) | {x['v_isfalse_claim']}")
