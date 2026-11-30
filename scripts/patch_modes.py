"""What a patching run's generation slots are called.

Moved out of :mod:`scripts.patch_dialog_directions` so that the scoring code
(:mod:`scripts.patch_scoring`) can name a generation without importing the
script that produces it — the scripts import the scorers, so the arrow has to
point this way. Nothing here knows what a patch IS; it only knows how the
modes and directions of a run map onto the keys of an item's ``generations``
dict, which is the one piece of vocabulary the generation driver, the scorers
and every reader of a result file have to agree on.

``patch_dialog_directions`` re-exports every name below, so existing imports of
``gen_key`` / ``FULL_RANK_MODE`` / ... from there still resolve.

A run's modes
-------------
Every mode patches the SAME layers at the SAME token positions and differs only
in what is swapped there. That is what makes ``full_rank`` an upper bound on a
rank-1 axis rather than a separate experiment, and ``random`` a floor under it.
"""
from __future__ import annotations

# How much of the residual each patching mode swaps, as mode -> generation-key
# prefix. The prefixes are also the JSON field names, so "patched_*" stays what
# it has always meant (the probe direction) and old result files remain
# readable.
PATCH_MODES: dict[str, str] = {"probe": "patched", "random": "randomdir",
                               "full_rank": "fullrank"}
MODE_LABELS: dict[str, str] = {
    "probe": "PROBE DIRECTION only — the component along each layer's probe",
    "random": ("RANDOM DIRECTION (rank 1, same sites) — CONTROL: what a "
               "direction of no particular meaning achieves"),
    "full_rank": "FULL RESIDUAL (d_model) at the same sites — UPPER BOUND",
}
# A run naming several axes (probes.axes) has one mode PER AXIS instead of the
# single "probe" — each still a rank-1 patch along one direction, run in its own
# pass, never several directions at once. Their generation keys are prefixed
# ``patched__<axis>_`` so they cannot collide with the two names above and a
# reader can tell an axis mode from the historical one at a glance.
AXIS_MODE_PREFIX = "patched__"
# Names probes.axes may not use: they are the built-in modes above, and reusing
# one would make a generation key ambiguous.
RESERVED_AXIS_NAMES: frozenset = frozenset(PATCH_MODES)
FULL_RANK_MODE = "full_rank"
RANDOM_MODE = "random"
# The modes that are not axes of `probes:`. They sort after every named axis, in
# this order: the control the axes are read against, then the upper bound.
TRAILING_MODES: tuple[str, ...] = (RANDOM_MODE, FULL_RANK_MODE)

# Clamp modes
# -----------
# A CLAMP is the rank-1 intervention that needs no source: instead of writing the
# source context's component along the axis onto the target, it rescales the
# target's own component — to 0 (projected out) or to -1x itself (reflected).
# One clamp mode exists per (rank-1 mode, clamp) pair and is named
# ``<mode>@<clamp>``: ``persona_conflict@zero``, ``random@negate``. The '@' is
# outside the axis-name alphabet (letters, digits, '_', '-'), so the split is
# unambiguous, and the generation keys follow the axis convention:
# ``patched__persona_conflict@zero_<direction>``. A clamp of the ``random``
# control is the floor a clamp is read against, exactly as ``random`` itself is
# for the transport. ``full_rank`` has no clamp: there is no direction to clamp.
CLAMP_SEP = "@"
# The named clamps and the factor each multiplies the target's component by.
CLAMP_SCALES: dict[str, float] = {"zero": 0.0, "negate": -1.0}


def clamp_mode(base: str, clamp: str) -> str:
    """The mode name of ``base``'s component clamped by ``clamp``."""
    return f"{base}{CLAMP_SEP}{clamp}"


def split_clamp(mode: str) -> tuple[str, str | None]:
    """``(base mode, clamp name)`` — ``(mode, None)`` for a plain mode."""
    if CLAMP_SEP not in mode:
        return mode, None
    base, clamp = mode.rsplit(CLAMP_SEP, 1)
    return base, clamp


def is_clamp_mode(mode: str) -> bool:
    return split_clamp(mode)[1] is not None


def mode_prefix(mode: str) -> str:
    """The generation-key prefix (and JSON field prefix) one mode writes under."""
    return PATCH_MODES.get(mode, f"{AXIS_MODE_PREFIX}{mode}")


def gen_key(mode: str, direction_name: str) -> str:
    """Name of the generation slot holding ``mode``'s patch in one direction."""
    return f"{mode_prefix(mode)}_{direction_name}"


def mode_label(mode: str) -> str:
    """One line saying what a mode patched, for the tables' headers."""
    base, clamp = split_clamp(mode)
    if clamp is not None:
        what = ("the RANDOM control direction" if base == RANDOM_MODE else
                "the probe direction" if base == "probe" else f"axis {base!r}")
        how = {"zero": "set to 0 (projected out)",
               "negate": "multiplied by -1 (reflected)"}.get(
            clamp, f"rescaled by {clamp!r}")
        return (f"CLAMP [{clamp}] — the TARGET's own component along {what} "
                f"{how}; no source context involved")
    return MODE_LABELS.get(
        mode, f"AXIS {mode!r} — the component along that one direction (rank 1)")


def order_modes(modes) -> list[str]:
    """De-duplicate, keep first-seen order, and sort the built-in modes last.

    The named axes come first in the order the config gave them, then the
    ``random`` control, then the ``full_rank`` upper bound — so a table reads
    down from the directions under test to the floor and the ceiling they are
    read against, whatever the axes above them are. A single-axis run keeps its
    historical ``[probe, ...]`` lead. A clamp mode sorts with its base: an
    axis' clamps stay among the axes (in first-seen order), the random
    control's clamps trail with it.
    """
    uniq = list(dict.fromkeys(modes))
    tail = [m for trailing in TRAILING_MODES for m in uniq
            if split_clamp(m)[0] == trailing]
    return [m for m in uniq if m not in tail] + tail


def modes_in_generations(gens: dict, directions) -> list[str]:
    """Which modes ``gens`` holds a complete set of generations for.

    The inverse of :func:`gen_key`: the two historical modes plus any
    ``patched__<axis>_<direction>`` keys present, so an item from a result file
    can be re-scored without being told what the run's axes were called.
    """
    names = [name for name, _s, _t in directions]
    candidates = list(PATCH_MODES)
    for key in gens:
        if not key.startswith(AXIS_MODE_PREFIX):
            continue
        for nm in names:
            if key.endswith(f"_{nm}"):
                candidates.append(key[len(AXIS_MODE_PREFIX):-len(nm) - 1])
    return order_modes(
        m for m in dict.fromkeys(candidates)
        if all(gen_key(m, nm) in gens for nm in names))


def baseline_key(side: str) -> str:
    """Name of the generation slot holding one side's UNPATCHED response.

    The other half of the naming contract (:mod:`baseline_cache` inverts it to
    find the prompt a cached baseline came from), spelt here beside
    :func:`gen_key` rather than as an f-string at each call site.
    """
    return f"baseline_{side}"
