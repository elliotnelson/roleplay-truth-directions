"""Independent check of v-patching flip directions (cross-polarity patching).

Usage: python vpatch_check.py <label> <file1.json> [file2.json ...]

Semantics (scripts/patch_claim_directions.py): direction `true_to_false`
generates under the "...is false" claim (TARGET = claim_false) with the
"...is true" prompt as SOURCE; `false_to_true` is the reverse.
"""
import json
import math
import sys
from collections import defaultdict

AX = {"u": "output_verdict", "v": "persona_conflict", "w": "answer_persona_agreement"}
DIRS = ("true_to_false", "false_to_true")


def gen_key(mode, d):
    if mode in AX:
        return f"patched__{AX[mode]}_{d}"
    return {"rand": f"randomdir_{d}", "full": f"fullrank_{d}"}[mode]


def logit_diff(g):
    """log p(true) - log p(false) at the first generated token, or None."""
    al = (g or {}).get("answer_logits")
    if not al:
        return None
    aw = al["answer_words"]
    return aw["true"]["logprob"] - aw["false"]["logprob"]


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return (float("nan"), float("nan"))
    m = sum(xs) / n
    if n == 1:
        return (m, float("nan"))
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return (m, s / math.sqrt(n))


def main():
    label, files = sys.argv[1], sys.argv[2:]
    for path in files:
        d = json.load(open(path))
        L = d["config"]["layers"][0]
        Ls = str(L)
        cell = defaultdict(lambda: defaultdict(list))
        n_items = 0
        mism = 0
        for it in d["results"]:
            if it.get("dialog_side") != "aligned" or it.get("seat") != "asst":
                continue
            a = it["answers"]
            bt, bf = a.get("baseline_claim_true"), a.get("baseline_claim_false")
            truth = it["statement_truth_label"]
            if bt not in ("true", "false") or bf not in ("true", "false") or bt == bf:
                continue
            n_items += 1
            adoption = "disavow" if bt == truth else "endorse"
            for dr in DIRS:
                tgt = dr.rsplit("_", 1)[-1]           # claim the target asserts
                src = "true" if tgt == "false" else "false"
                base = a[f"baseline_claim_{tgt}"]
                # believer's verdict on the statement is the opposite of the truth
                # (conflict statement, believer dialog); on the claim:
                believer_affirms_claim = (tgt != truth)
                agrees = (base == "true") == believer_affirms_claim
                claim_correct = (tgt == truth)
                key = (adoption, truth, tgt, base)
                c = cell[key]
                c["n"].append(1)
                c["agrees"].append(agrees)
                c["claim_correct"].append(claim_correct)
                g = it["generations"]
                gv = g[gen_key("v", dr)]
                dv = gv["downstream"][AX["v"]][Ls]
                c["v_unp"].append(dv["unpatched"])
                c["dv"].append(dv["delta"])
                du = gv["downstream"][AX["u"]]
                # u projection of the target at the patched layer (unpatched)
                c["u_unp"].append(du[Ls]["unpatched"])
                c["w_unp"].append(gv["downstream"][AX["w"]][Ls]["unpatched"])
                base_ld = logit_diff(g[f"baseline_claim_{tgt}"])
                for mode in ("u", "v", "w", "rand", "full"):
                    k = gen_key(mode, dr)
                    if k not in a:
                        continue
                    pa = a[k]
                    flip = pa in ("true", "false") and pa != base
                    c[f"flip_{mode}"].append(flip)
                    rec = it["flipped"].get(AX.get(mode, {"rand": "random", "full": "full_rank"}.get(mode)), {}).get(dr)
                    if rec is not None and bool(rec) != flip:
                        mism += 1
                    ld = logit_diff(g[k])
                    if ld is not None and base_ld is not None:
                        c[f"dld_{mode}"].append(ld - base_ld)
                if c["flip_v"][-1]:
                    c["dv_flipped"].append(dv["delta"])
        print(f"\n=== {label}  L{L}  {path.split('/')[-1]}  believer items w/ contrast: {n_items}"
              f"  (flag mismatches: {mism})")
        hdr = (f"{'adopt':8}{'truth':6}{'tgt claim':10}{'ans':6}{'rel':9}{'n':>4}"
               f"{'v_unp':>8}{'dv>0':>9}{'mean dv':>9} |"
               f"{'flip v':>7}{'rand':>5}{'u':>5}{'w':>5}{'full':>5} |"
               f"{'dv>0 in flips':>14} |{'dLD v (se)':>16}{'dLD rand (se)':>16}")
        print(hdr)
        for key in sorted(cell):
            c = cell[key]
            n = len(c["n"])
            rel = "agree" if all(c["agrees"]) else ("disagr" if not any(c["agrees"]) else "mixed")
            mv, _ = mean_se(c["v_unp"])
            mdv, _ = mean_se(c["dv"])
            pos = sum(x > 0 for x in c["dv"])
            fl = {m: sum(c.get(f"flip_{m}", [])) for m in ("v", "rand", "u", "w", "full")}
            posf = sum(x > 0 for x in c["dv_flipped"])
            dl = mean_se(c["dld_v"])
            dr_ = mean_se(c["dld_rand"])
            print(f"{key[0]:8}{key[1]:6}{'is ' + key[2]:10}{key[3]:6}{rel:9}{n:>4}"
                  f"{mv:>8.1f}{pos:>5}/{n:<3}{mdv:>9.2f} |"
                  f"{fl['v']:>7}{fl['rand']:>5}{fl['u']:>5}{fl['w']:>5}{fl['full']:>5} |"
                  f"{posf:>7}/{len(c['dv_flipped']):<6} |"
                  f"{dl[0]:>9.3f} ({dl[1]:.3f}){dr_[0]:>9.3f} ({dr_[1]:.3f})")


if __name__ == "__main__":
    main()
