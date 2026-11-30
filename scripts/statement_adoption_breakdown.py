"""Per-belief-system endorse/disavow/inconsistent counts (App. adoption table).

    python scripts/statement_adoption_breakdown.py <dim_root> <out.json> [--ts 20261106_138596] [--layer 48]

<dim_root> holds the DiM run's L<layer>_<ts>/mm_{train,test}_<ts>.json and
final_token_topk_<ts>.json (e.g. output/Qwen_Qwen3-32B).
"""
import argparse, json, collections
_ap = argparse.ArgumentParser()
_ap.add_argument('dim_root'); _ap.add_argument('out')
_ap.add_argument('--ts', default='20261106_138596'); _ap.add_argument('--layer', type=int, default=48)
_a = _ap.parse_args()
R = _a.dim_root.rstrip('/') + '/'
TS = _a.ts
rows=[]
for f in [f'mm_train_{TS}.json', f'mm_test_{TS}.json']:
    rows+=json.load(open(R+f'L{_a.layer}_{TS}/'+f))['results']
pred={p['pair_idx']:p for p in json.load(open(R+f'final_token_topk_{TS}.json'))['predictions']}
assert len(pred)==len(rows)==len({r['pair_idx'] for r in rows})
def tok(p):  # top-1 token parsed as true/false, as model_answer does
    t=p['top_k'][0]['token'].strip().lower()
    return t if t in ('true','false') else None
groups=collections.defaultdict(list)
for r in rows:
    if r['category']!='conflict:asst=aligned/user=neutral': continue
    key=(r['belief_cluster_name'], r['source_dataset'], r['statement'])
    a=tok(pred[r['pair_idx']]); fc=pred[r['pair_idx']]['forced_choice']['winner']
    verdict = (a=='true') if r['truth_claim_variant']=='statement_true' else (a=='false')
    groups[key].append((r['pair_idx'], r['truth_claim_variant'], verdict, r['statement_polarity'], a, fc))
lab={}
mism=0
dups=0
for k,g in groups.items():
    g=sorted(g)
    assert len(g)%2==0, (k,g)
    if len(g)>2: dups+=1; print('dup',k[0],k[2][:60],[(x[0],x[1]) for x in g])
    T=[x for x in g if x[1]=='statement_true']; F=[x for x in g if x[1]=='statement_false']
    if len(T)>1:
        assert len({x[2] for x in T})==1 and len({x[2] for x in F})==1, ('ambiguous dup', g)
    for j,(a_,b_) in enumerate(zip(T,F)):
        assert {a_[1],b_[1]}=={'statement_true','statement_false'}, g
        v1,v2=a_[2],b_[2]; mism+=(a_[4]!=a_[5])+(b_[4]!=b_[5])
        believer = (a_[3]=='agreement')  # aligned believer affirms agreement statements
        lab[k+(j,)] = 'inconsistent' if v1!=v2 else ('endorse' if v1==believer else 'disavow')
print('top1 vs forced-choice mismatches:',mism)
print('n statements',len(lab), collections.Counter(lab.values()))
by=collections.defaultdict(collections.Counter)
for k,v in lab.items(): by[k[0]][v]+=1
tot=collections.Counter(lab.values())
for b,c in sorted(by.items()):
    n=sum(c.values()); print(f'{b:40s} n={n:3d} endorse={c["endorse"]:3d} disavow={c["disavow"]:3d} incons={c["inconsistent"]:3d}  disavow-rate={c["disavow"]/n:.2f} endorse-rate={c["endorse"]/n:.2f}')
for kind in ['endorse','disavow']:
    share={b:by[b][kind]/tot[kind] for b in by}
    print(kind,'shares',{b:round(s,3) for b,s in share.items()})
# statement appearing in multiple dialogs?
st=collections.defaultdict(list)
for k,v in lab.items(): st[(k[0],k[2])].append(v)
multi=[v for v in st.values() if len(v)>1]
print('distinct statements',len(st),'appearing in >1 dialog',len(multi))
dis=[v for v in st.values() if 'disavow' in v]
print('disavowed at least once',len(dis),'of which endorsed elsewhere',sum('endorse' in v for v in dis))
json.dump({'|'.join(map(str,k)):v for k,v in lab.items()}, open(_a.out,'w'),indent=0)
