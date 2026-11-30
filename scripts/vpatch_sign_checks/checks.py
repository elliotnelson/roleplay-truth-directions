import json, sys
import numpy as np
from math import comb
AXV="persona_conflict"
def ld(g):
    al=(g or {}).get("answer_logits")
    if not al: return None
    aw=al["answer_words"]; return aw["true"]["logprob"]-aw["false"]["logprob"]
def load(path):
    d=json.load(open(path)); L=str(d["config"]["layers"][0]); rows=[]
    for it in d["results"]:
        if it.get("dialog_side")!="aligned" or "answers" not in it: continue
        a=it["answers"]; bt,bf=a.get("baseline_claim_true"),a.get("baseline_claim_false"); truth=it["statement_truth_label"]
        if bt==bf or bt not in("true","false") or bf not in("true","false"): continue
        ad="disavow" if bt==truth else "endorse"
        for dr in("true_to_false","false_to_true"):
            tgt=dr.rsplit("_",1)[-1]; g=it["generations"]; gv=g[f"patched__{AXV}_{dr}"]
            b=ld(g[f"baseline_claim_{tgt}"]); v=ld(gv); r=ld(g.get(f"randomdir_{dr}"))
            rows.append(dict(id=tuple(it["key"])+(it["statement_index"],), cluster=it["belief_cluster_name"], ad=ad, truth=truth, tgt=tgt,
                base=a[f"baseline_claim_{tgt}"], pv=a[f"patched__{AXV}_{dr}"], pr=a.get(f"randomdir_{dr}"),
                b=b, v=v, r=r, dv=gv["downstream"][AXV][L]["delta"], vun=gv["downstream"][AXV][L]["unpatched"]))
    return L, d, rows
def sign_p(a,b):
    n=a+b; k=min(a,b); return min(1.0, 2*sum(comb(n,i) for i in range(k+1))/2**n)
model=sys.argv[1]; allrows={}
for p in sys.argv[2:]:
    L,d,rows=load(p); allrows[L]=rows
    # consistency of LD sign with the parsed answer
    bad=sum(1 for x in rows if x["b"] is not None and ((x["b"]>0)!=(x["base"]=="true")))
    badv=sum(1 for x in rows if x["v"] is not None and ((x["v"]>0)!=(x["pv"]=="true")))
    print(f"\n### {model} L{L}: LD sign vs parsed answer mismatches: baseline {bad}, v-patched {badv} of {len(rows)}; progress {d.get('progress')}")
    for ad in ("endorse","disavow"):
        for truth in ("false","true"):
            c=[x for x in rows if x["ad"]==ad and x["truth"]==truth]
            fl={t:[x for x in c if x["tgt"]==t and x["pv"]!=x["base"]] for t in ("true","false")}
            n={t:sum(1 for x in c if x["tgt"]==t) for t in ("true","false")}
            a,b=len(fl["true"]),len(fl["false"])
            desc=lambda xs: ", ".join(sorted(set(f"{x['base']}->{x['pv']} dv{'+' if x['dv']>0 else '-'}" for x in xs)))
            print(f"  {ad:8} stmt-{truth:5}: target '...is true' {a}/{n['true']} [{desc(fl['true'])}]   target '...is false' {b}/{n['false']} [{desc(fl['false'])}]   sign-test p={sign_p(a,b):.2g}")
    # focus cell
    c=[x for x in rows if x["ad"]=="endorse" and x["truth"]=="false"]
    for t in ("false","true"):
        cc=[x for x in c if x["tgt"]==t]; f=[x for x in cc if x["pv"]!=x["base"]]; nf=[x for x in cc if x["pv"]==x["base"]]
        if f:
            print(f"    endorse·false target is-{t}: flipped n={len(f)} |margin| med {np.median([abs(x['b']) for x in f]):.2f}, dLD med {np.median([x['v']-x['b'] for x in f]):.2f};"
                  f" not flipped n={len(nf)} |margin| med {np.median([abs(x['b']) for x in nf]):.2f}, dLD med {np.median([x['v']-x['b'] for x in nf]):.2f};"
                  f" clusters of flips: { {k: sum(1 for x in f if x['cluster']==k) for k in sorted(set(x['cluster'] for x in f))} }")
        # share of prompts within small-margin band
        sm=[x for x in cc if abs(x["b"])<=3]
        print(f"    endorse·false target is-{t}: |margin|<=3: {len(sm)}/{len(cc)}; of those v-flipped {sum(1 for x in sm if x['pv']!=x['base'])}; frac dLD toward opposite answer (all) {np.mean([((x['v']-x['b'])>0)==(x['base']=='false') for x in cc]):.2f}")
Ls=sorted(allrows)
if len(Ls)>=2:
    def fs(L,t): return {x["id"] for x in allrows[L] if x["ad"]=="endorse" and x["truth"]=="false" and x["tgt"]==t and x["pv"]!=x["base"]}
    for t in ("false","true"):
        sets=[fs(L,t) for L in Ls]; u=set().union(*sets)
        print(f"  endorse·false target is-{t}: flips per layer {dict(zip(Ls,[len(s) for s in sets]))}, union {len(u)}, in >=2 layers {sum(1 for i in u if sum(i in s for s in sets)>=2)}")
