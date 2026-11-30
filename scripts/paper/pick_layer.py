"""Print the patching-run JSON(s) whose patched layer is LAYER.

    python scripts/paper/pick_layer.py 48 output/.../patch_claim_directions/patchclaim_*.json

Each patch_claim_directions / patch_dialog_directions run patches one layer,
recorded in config.layers. Exits non-zero if no file matches.
"""
import json
import sys

layer = int(sys.argv[1])
hits = []
for path in sys.argv[2:]:
    with open(path) as fh:
        cfg = json.load(fh).get("config", {})
    if list(cfg.get("layers") or []) == [layer]:
        hits.append(path)
if not hits:
    sys.exit(f"no run patched at layer {layer} among {len(sys.argv) - 2} files")
print("\n".join(hits))
