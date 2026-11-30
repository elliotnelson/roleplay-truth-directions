import json, sys, numpy as np
from collections import defaultdict
def lo(g):
    al=(g or {}).get("answer_logits")
    if not al: return None
    aw=al["answer_words"]; return aw["true"]["logprob"]-aw["false"]["logprob"]
for path in sys.argv[1:]:
    d=json.load(open(path)); L=d["config"]["layers"][0]
    c=defaultdict(lambda: defaultdict(list))
    for it in d["results"]:
        a=it.get("answers")
        if not a or it.get("dialog_side")!="aligned" or it.get("seat")!="asst": continue
        bt,bf=a.get("baseline_claim_true"),a.get("baseline_claim_false"); truth=it["statement_truth_label"]
        if bt==bf or bt not in("true","false") or bf not in("true","false"): continue
        ad="disavow" if bt==truth else "endorse"
        for dr in("true_to_false","false_to_true"):
            tgt=dr.rsplit("_",1)[-1]; base=a[f"baseline_claim_{tgt}"]; g=it["generations"]
            correct = (tgt==truth)  # claim correct?
            vdir = "+v->-v" if correct else "-v->+v"
            b=lo(g[f"baseline_claim_{tgt}"])
            for m,k,ka in (("v",f"patched__persona_conflict_{dr}",f"patched__persona_conflict_{dr}"),("r",f"randomdir_{dr}",f"randomdir_{dr}")):
                p=lo(g.get(k)); x=c[(ad,vdir,base,m)]
                x["flip"].append(a[ka]!=base)
                if p is not None and b is not None: x["d"].append(p-b); x["b"].append(b)
    print(f"\n{path.split('/')[-1]} L{L}")
    print("  regime  patch    ans   | v: flips/n  medΔLO meanΔLO %up | rand: flips medΔLO meanΔLO %up | med base LO")
    for ad in("endorse","disavow"):
        for vdir in("+v->-v","-v->+v"):
            for base in("true","false"):
                xv=c[(ad,vdir,base,"v")]; xr=c[(ad,vdir,base,"r")]
                if not xv["flip"]: continue
                dv=np.array(xv["d"]); dr_=np.array(xr["d"])
                print(f"  {ad:7} {vdir} {base:5} | {sum(xv['flip']):3}/{len(xv['flip']):<4} {np.median(dv):+6.2f} {dv.mean():+6.2f} {100*(dv>0).mean():4.0f} | {sum(xr['flip']):3} {np.median(dr_):+6.2f} {dr_.mean():+6.2f} {100*(dr_>0).mean():4.0f} | {np.median(xv['b']):+6.2f}")
