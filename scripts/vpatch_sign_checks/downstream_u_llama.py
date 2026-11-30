"""Llama analogue of Table vpatch-downstream-u: <s_i Delta_i(l')>/sigma_l' of the
v-patch at layer L on u at later layers, the carried-forward value in
parentheses, and the log-odds column. Believer dialogs, assistant seat.

Usage: PYTHONPATH=. python scripts/vpatch_sign_checks/downstream_u_llama.py <patchclaim json> <dim_root> <dim_ts> [later layers...]
"""
import json, sys
from pathlib import Path
import numpy as np
from scripts.plot_lr_axis_cosines import dim_axes
path, root, ts = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
d = json.load(open(path)); L = d["config"]["layers"][0]
later = [int(x) for x in sys.argv[4:]]
sig = {int(k): v["std"] for k, v in d["downstream_summary"]["global"]["output_verdict"].items()}
u_l, v_l, w_l = dim_axes(root, ts, L, "asst", axes="u4ved")
print("check: |cos| stored at patched layer", d["config"]["probes_axis_cos"][str(L)], " rebuilt v.w", float(v_l @ w_l))
cos = {l: float(v_l @ dim_axes(root, ts, l, "asst", axes="u4ved")[0]) for l in later}
def lo(g):
    al = (g or {}).get("answer_logits")
    if not al: return None
    aw = al["answer_words"]; return aw["true"]["logprob"] - aw["false"]["logprob"]
acc = {}; base_all = []
for it in d["results"]:
    a = it.get("answers")
    if not a: continue
    bt, bf = a.get("baseline_claim_true"), a.get("baseline_claim_false"); truth = it["statement_truth_label"]
    for dr in ("true_to_false", "false_to_true"):
        tgt = dr.rsplit("_", 1)[-1]; b = lo(it["generations"][f"baseline_claim_{tgt}"])
        if b is not None: base_all.append(b)
        if it.get("dialog_side") != "aligned" or bt == bf or bt not in ("true","false") or bf not in ("true","false"): continue
        ad = "disavow" if bt == truth else "endorse"; s = 1 if a[f"baseline_claim_{tgt}"] == "true" else -1
        for mode, key in (("v", f"patched__persona_conflict_{dr}"), ("rand", f"randomdir_{dr}")):
            g = it["generations"][key]; ds = g["downstream"]
            r = acc.setdefault((mode, ad), {"lo": [], **{l: [] for l in later}, **{("cf", l): [] for l in later}})
            dv = ds["persona_conflict"][str(L)]["delta"]
            for l in later:
                r[l].append(s * ds["output_verdict"][str(l)]["delta"] / sig[l])
                r[("cf", l)].append(s * dv * cos[l] / sig[l])
            r["lo"].append(s * (lo(g) - b))
slo = float(np.std(base_all))
print(f"L{L}; sigma_u {({l: round(sig[l],3) for l in later})}; cos(v_L,u_l') {({l: round(c,3) for l,c in cos.items()})}; sigma_LO {slo:.2f}")
se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
for (mode, ad), r in sorted(acc.items()):
    cells = "  ".join(f"l'={l}: {np.mean(r[l]):+.4f}±{se(r[l]):.3f}" + (f" ({np.mean(r[('cf',l)]):+.4f})" if mode == "v" else "") for l in later)
    print(f"  {mode:5}{ad:8} n={len(r['lo']):4}  {cells}  | log-odds {np.mean(r['lo'])/slo:+.4f}±{se(r['lo'])/slo:.3f} ({np.mean(r['lo']):+.2f} nats)")
