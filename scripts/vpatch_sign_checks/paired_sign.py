import json, sys, numpy as np
from scipy.stats import wilcoxon
def lo(g):
    al=(g or {}).get("answer_logits")
    if not al: return None
    aw=al["answer_words"]; return aw["true"]["logprob"]-aw["false"]["logprob"]
for path in sys.argv[1:]:
    d=json.load(open(path)); L=d["config"]["layers"][0]
    print(f"\n{path.split('/')[-1]} L{L}   s = [dLO(+v->-v) - dLO(-v->+v)]/2 (char reading: s>0);  k = -[sum]/2 (common push to 'false')")
    for m,pre in (("v","patched__persona_conflict_"),("rand","randomdir_")):
        for ad in ("endorse","disavow"):
            S=[];K=[]
            for it in d["results"]:
                a=it.get("answers")
                if not a or it.get("dialog_side")!="aligned" or it.get("seat")!="asst": continue
                bt,bf=a.get("baseline_claim_true"),a.get("baseline_claim_false"); truth=it["statement_truth_label"]
                if bt==bf or bt not in("true","false") or bf not in("true","false"): continue
                if ("disavow" if bt==truth else "endorse")!=ad: continue
                g=it["generations"]; dd={}
                for dr in("true_to_false","false_to_true"):
                    tgt=dr.rsplit("_",1)[-1]; b=lo(g[f"baseline_claim_{tgt}"]); p=lo(g.get(pre+dr))
                    if b is None or p is None: break
                    dd["+" if tgt==truth else "-"]=p-b
                else:
                    S.append((dd["+"]-dd["-"])/2); K.append(-(dd["+"]+dd["-"])/2)
            S=np.array(S);K=np.array(K)
            ps=wilcoxon(S).pvalue if np.any(S) else 1; pk=wilcoxon(K).pvalue if np.any(K) else 1
            print(f"  {m:4} {ad:7} n={len(S):3}  s: med {np.median(S):+.2f} mean {S.mean():+.2f} frac>0 {np.mean(S>0):.2f} frac<0 {np.mean(S<0):.2f} p={ps:.1g} | k: med {np.median(K):+.2f} mean {K.mean():+.2f} p={pk:.1g}")
