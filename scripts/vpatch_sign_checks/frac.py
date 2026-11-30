import json, sys
import numpy as np
AXV="persona_conflict"
def ld(g):
    al=(g or {}).get("answer_logits")
    if not al: return None
    aw=al["answer_words"]; return aw["true"]["logprob"]-aw["false"]["logprob"]
for p in sys.argv[2:]:
    d=json.load(open(p)); L=d["config"]["layers"][0]; cell={}
    for it in d["results"]:
        if it.get("dialog_side")!="aligned" or "answers" not in it: continue
        a=it["answers"]; bt,bf=a.get("baseline_claim_true"),a.get("baseline_claim_false"); truth=it["statement_truth_label"]
        if bt==bf or bt not in("true","false") or bf not in("true","false"): continue
        ad="disavow" if bt==truth else "endorse"
        for dr in("true_to_false","false_to_true"):
            tgt=dr.rsplit("_",1)[-1]; g=it["generations"]
            b=ld(g[f"baseline_claim_{tgt}"]); v=ld(g[f"patched__{AXV}_{dr}"]); r=ld(g.get(f"randomdir_{dr}"))
            cell.setdefault((ad,truth,tgt),[]).append((b,v-b,r-b))
    print(f"--- {sys.argv[1]} L{L}: cell, n, median |margin|, v: n(dLD<0)/n(=0)/n(>0), rand: n(<0)/(=0)/(>0)")
    for k in sorted(cell):
        x=np.array(cell[k]); n=len(x)
        f=lambda c:(int((x[:,c]<0).sum()),int((x[:,c]==0).sum()),int((x[:,c]>0).sum()))
        print(f"  {k[0]:8} stmt-{k[1]:5} target is-{k[2]:5} n={n:3}  |margin| med {np.median(np.abs(x[:,0])):5.2f}  v {f(1)}  rand {f(2)}")
