"""Print the Jacobian-lens token lists behind the J-lens tables.

    python scripts/paper/print_jlens.py <jlensdecomp_*.json> [--layers 46 48 50] [--top 10]

results[<axis>][<layer>]["readout"]["pos"|"neg"] is the top-40 list by readout
(rank = list index + 1; pos = the + pole); ["cosine"][pole][0]["score"] is that
pole's largest |cos|. Axes: output_verdict (u), persona_conflict (v),
answer_persona_agreement (w), random_control. The paper's tables were written by
hand from these lists (Chinese tokens translated).
"""
import argparse
import json

NAMES = {"output_verdict": "u", "persona_conflict": "v",
         "answer_persona_agreement": "w", "random_control": "random"}

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--layers", type=int, nargs="*")
ap.add_argument("--top", type=int, default=10)
a = ap.parse_args()
res = json.load(open(a.path))["results"]
for axis, by_layer in res.items():
    for layer in sorted(by_layer, key=int):
        if a.layers and int(layer) not in a.layers:
            continue
        r = by_layer[layer]
        for pole in ("pos", "neg"):
            toks = [t["token"] if isinstance(t, dict) else t for t in r["readout"][pole][: a.top]]
            cos = r.get("cosine", {}).get(pole, [{}])[0].get("score")
            cos_s = f"  max|cos|={cos:.3f}" if isinstance(cos, (int, float)) else ""
            print(f"{NAMES.get(axis, axis):>6} L{layer:>2} {'+' if pole == 'pos' else '-'}{cos_s}: {toks!r}")
