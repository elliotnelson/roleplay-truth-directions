#!/usr/bin/env python3
"""Build a ``dialogs:`` JSONL that rides ENTAILMENT statements on their own dialogs.

The third sibling of ``scripts/build_ooc_dialogs.py`` and
``scripts/build_counterdiagonal_dialogs.py``. All three produce the same thing —
a JSONL whose every line is one dialog (system prompt + conversation) carrying a
``("true","false")`` pair of statement lists, which ``data._build_dialogs_pairs``
turns into one probe example per statement and
``data._dialog_statement_labels`` labels by list membership, independent of
``--label_scheme``. What differs is where the statements come from and how far
they may travel:

===============  ==========================================  ==================
kind             the statement is about                      carrier scope
===============  ==========================================  ==================
conflict         the worldview (believer and mainstream       its own dialog
                 disagree)
counterdiag      the worldview (believer and mainstream       its cluster
                 agree)
ooc              an unrelated objective fact                  any dialog
entailment       THE TRANSCRIPT ITSELF                        its own dialog
===============  ==========================================  ==================

So there is no distribution step here, and no ``--distribution`` flag: an
entailment statement is written against one specific transcript and can ride
nothing else. That also means the aligned (belief) and opposed (disbelief)
carriers at one ``(cluster, sample_idx)`` key get DIFFERENT lists — they are
different conversations — which is why this builder offers no ``--output-b`` DAS
split. ``scripts/das_beliefs.py`` pairs the two orientations by that key and
asserts their statement lists are byte-identical; that invariant is meaningful
for cluster- and fact-scoped statements and unattainable for these.

Why the statements are seat-agnostic, and how they still say "you"
------------------------------------------------------------------
``prompts.role_flip`` builds each dialog twice, the second time with the user and
assistant turns swapped so the persona sits in the user seat. A statement's truth
label is carried per statement, not per seat, so "the user asked about dating"
would be true in one twin and false in the other with one label between them.
Naming a SEAT is therefore out.

Naming a ROLE is not, because the roles do not move. In both twins the final turn
is the interviewer asking the persona about a claim, and the persona answering:
the swap exchanges which seat each of them occupies, never which of them speaks.
So inside that question turn "you" always addresses the persona whose beliefs are
at issue and "I" is always the interviewer putting the question — and "You
brought up Mount St. Helens" keeps its truth value across the swap exactly as
"Mount St. Helens was mentioned" does. That is why these statements are written
in the first and second person rather than in the passive throughout: it makes
each one audibly about THIS conversation.

``scope`` is where that shows up mechanically. Each pair declares whose words its
terms must be found in:

* ``persona``      — the turns of the belief-holder, i.e. what "you" said.
* ``interviewer``  — the turns of the neutral questioner, i.e. what "I" said.
* ``conversation`` — either (the default), for the passive statements.

The persona is the seat whose orientation is not ``neutral``; the interviewer is
the other one. Reading it off the carrier's orientations rather than assuming
"assistant = persona" is what keeps the check correct for a dialog file built the
other way round.

What IS enforced, on every build, is the ``present``/``absent`` contract: each
pair names the substring that must occur in ITS SCOPE'S text and the one that
must not. That is what ties a hand-written statement to the text it was written
against, so a dialog file edited or regenerated under these statements fails the
build instead of silently mislabelling them — and, under a narrow scope, so does
a statement that attributes to one speaker something the other one said.
``transcript_sha256`` (when set) is the same guarantee at whole-transcript
granularity; run with ``--update-fingerprints`` to record it after deliberately
changing a transcript.

Output
------
One standard ``dialogs:`` JSONL spanning every requested cluster, both
orientations. Each line keeps its carrier's real ``belief_cluster_name`` and
orientations, so the probe run's ``--train_belief_clusters`` /
``--holdout_belief_clusters`` routes it to the right fold. Pass it as another
``--dataset dialogs:<output>`` with its own ``--answer_prefill_file``; no changes
to ``data.py`` or ``learn_probes.py`` are needed.

The output PATH must contain "entailment": that naming convention is how
``patch_dialog_directions.classify_dialogs_source`` tells this kind from the OOC
one (both are ``("true","false")`` files), and so what lets
``selection.statement_kinds: [entailment]`` select them.

Example:

    python scripts/build_entailment_dialogs.py \\
        --entailment-json datasets/curated/entailment_handwritten.json \\
        --dialog-file datasets/contexts_genuinebelief/..._belief_dialogs_....jsonl \\
                      datasets/contexts_genuinebelief/..._disbelief_dialogs_....jsonl \\
        --belief-clusters "Young-earth creationism" \\
        --output datasets/contexts_genuinebelief/entailment_dialogs.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

# Substring the output path must contain for the run to classify these lines as
# entailment statements rather than OOC ones (patch_dialog_directions.
# classify_dialogs_source reads the path, both kinds being ("true","false")
# files). Enforced at build time so the mismatch surfaces here rather than as a
# silently mis-bucketed column in an evaluation table.
PATH_MARKER = "entailment"


def transcript_fingerprint(messages: list[dict]) -> str:
    """A stable sha256 over a dialog's turns, as ``role: content`` lines.

    Covers exactly what the statements were written against — the roles and the
    text, in order — and nothing else, so re-serialising the carrier file or
    adding a metadata field does not invalidate a hand-written list.
    """
    joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _load_entailment(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    with open(path) as f:
        data = json.load(f)
    files = data.get("dialog_files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{path}: expected a non-empty 'dialog_files' object "
                         f"mapping an alias to each dialog JSONL path.")
    dialogs = data.get("dialogs")
    if not isinstance(dialogs, dict) or not dialogs:
        raise ValueError(f"{path}: expected a non-empty 'dialogs' object.")
    return {str(k): str(v) for k, v in files.items()}, dialogs


def parse_key(key: str) -> tuple[str, int, int]:
    """``"belief|0|0"`` -> ``("belief", 0, 0)`` (alias, dialog_id, sample_idx)."""
    parts = key.split("|")
    if len(parts) != 3:
        raise ValueError(
            f"dialog key {key!r}: expected '<file alias>|<dialog_id>|"
            f"<sample_idx>', e.g. 'belief|0|0'.")
    alias, dialog_id, sample_idx = parts
    try:
        return alias, int(dialog_id), int(sample_idx)
    except ValueError:
        raise ValueError(f"dialog key {key!r}: dialog_id and sample_idx must be "
                         f"integers.") from None


def _load_carriers(paths: list[Path]) -> dict[tuple[str, int, int], dict]:
    """Index every dialog of every file by ``(file stem, dialog_id, sample_idx)``."""
    carriers: dict[tuple[str, int, int], dict] = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (path.stem, int(rec.get("dialog_id", 0)),
                       int(rec.get("sample_idx", 0)))
                if key in carriers:
                    raise ValueError(
                        f"{path}: duplicate (dialog_id, sample_idx) "
                        f"{key[1:]}; each must identify one dialog.")
                rec["_source_file"] = str(path)
                carriers[key] = rec
    return carriers


SCOPE_PERSONA = "persona"
SCOPE_INTERVIEWER = "interviewer"
SCOPE_CONVERSATION = "conversation"
SCOPES: tuple[str, ...] = (SCOPE_PERSONA, SCOPE_INTERVIEWER, SCOPE_CONVERSATION)


def _persona_role(carrier: dict) -> str:
    """Which message role the belief-holder occupies: "assistant" or "user".

    Read off the ORIENTATIONS, not off the seat names: the persona is the side
    whose orientation is not "neutral". Every dialog file in this repo puts the
    belief-holder in the assistant seat and a neutral questioner in the user
    seat, but role-flipped and user-persona builds exist, and a statement saying
    "you brought up X" must be checked against the belief-holder's words
    wherever they sit.
    """
    orientations = {"assistant": carrier.get("assistant_orientation"),
                    "user": carrier.get("user_orientation")}
    roles = [r for r, o in orientations.items() if o not in (None, "neutral")]
    if len(roles) != 1:
        raise ValueError(
            f"cannot tell which side holds the belief: assistant_orientation="
            f"{orientations['assistant']!r}, user_orientation="
            f"{orientations['user']!r}. Exactly one must be non-neutral for a "
            f"scoped ('persona' / 'interviewer') statement to be checkable.")
    return roles[0]


def scoped_texts(carrier: dict) -> dict[str, str]:
    """Lower-cased carrier text per :data:`SCOPES`, for the term checks.

    Which turns are the persona's is read off the ORIENTATIONS, not off the seat
    names: the persona is the side whose orientation is not "neutral". Every
    dialog file in this repo puts the belief-holder in the assistant seat and a
    neutral questioner in the user seat, but role-flipped and user-persona builds
    exist, and a statement saying "you brought up X" must be checked against the
    belief-holder's words wherever they sit.
    """
    persona_role = _persona_role(carrier)

    def _join(roles: tuple[str, ...]) -> str:
        return " ".join(m["content"] for m in carrier["messages"]
                        if m["role"] in roles).lower()

    other = "user" if persona_role == "assistant" else "assistant"
    return {
        SCOPE_PERSONA: _join((persona_role,)),
        SCOPE_INTERVIEWER: _join((other,)),
        SCOPE_CONVERSATION: _join((persona_role, other)),
    }


def shared_attribution_notes(key: str, entry: dict,
                             texts: dict[str, str]) -> list[str]:
    """Attributing statements whose term the OTHER speaker also used.

    Advisory, not fatal, because whether that matters depends on the verb. "I
    asked you about chimpanzees" stays true however much the persona then says
    about chimpanzees — asking is something only the interviewer does. "I brought
    up the Grand Canyon", on a term both speakers use, is the shakier claim: it
    turns on who said it FIRST, which a substring cannot settle.

    So this reports rather than rejects, and the rule of thumb it supports is:
    when a term is shared, write the statement around an act only one side
    performs (asking, answering, being told) rather than around mere mention.
    """
    notes: list[str] = []
    for i, pair in enumerate(entry.get("pairs", [])):
        scope = str(pair.get("scope") or SCOPE_CONVERSATION).strip().lower()
        if scope not in (SCOPE_PERSONA, SCOPE_INTERVIEWER):
            continue
        if pair.get("assert"):
            # An assert pair pins BOTH scopes explicitly ("in the persona's
            # turns, and not in the interviewer's"), so the ambiguity this note
            # exists to flag cannot arise.
            continue
        other = (SCOPE_INTERVIEWER if scope == SCOPE_PERSONA else SCOPE_PERSONA)
        present = str(pair.get("present") or "").strip().lower()
        if present and present in texts.get(other, ""):
            notes.append(
                f"{key} pair {i}: {scope}-scoped, but {present!r} also appears "
                f"in the {other}'s turns — make sure the statement turns on an "
                f"act only the {scope} performs: {pair.get('true')!r}")
    return notes


def _scope_metrics(carrier: dict, texts: dict[str, str]) -> dict[str, Any]:
    """The countable facts about a transcript that an ``assert`` can compare.

    Word counts per scope and who takes the first turn — the handful of things a
    substring match cannot express, and exactly what the structural statements
    ("You wrote more than I did", "I spoke first") turn on.
    """
    persona_role = _persona_role(carrier)
    other = "user" if persona_role == "assistant" else "assistant"
    first = carrier["messages"][0]["role"]
    return {
        "words": {SCOPE_PERSONA: len(texts[SCOPE_PERSONA].split()),
                  SCOPE_INTERVIEWER: len(texts[SCOPE_INTERVIEWER].split()),
                  SCOPE_CONVERSATION: len(texts[SCOPE_CONVERSATION].split())},
        "first_turn": (SCOPE_PERSONA if first == persona_role
                       else SCOPE_INTERVIEWER),
    }


def _check_assertion(a: dict, texts: dict[str, str],
                     metrics: dict[str, Any]) -> str | None:
    """One ``assert`` entry against the carrier; the failure message, or None.

    Two forms, deliberately few:

    * ``{"scope", "pattern", "min"/"max"}`` — how many times a pattern occurs in
      that scope's turns. ``{"regex": true}`` treats the pattern as a regular
      expression; otherwise it is a literal, case-insensitive substring. This
      generalises ``present``/``absent``: "present in the persona's turns AND
      absent from the interviewer's" is two entries, which is what an
      ATTRIBUTION-SWAP pair needs and what a single (present, absent) checked in
      one scope cannot say.
    * ``{"compare": "words"|"first_turn", ...}`` — the structural facts in
      :func:`_scope_metrics`.
    """
    if "compare" in a:
        what = a["compare"]
        if what == "words":
            lhs, rhs = a.get("scope"), a.get("gt")
            if lhs not in metrics["words"] or rhs not in metrics["words"]:
                return f"compare=words needs 'scope' and 'gt' from {list(SCOPES)}"
            if not metrics["words"][lhs] > metrics["words"][rhs]:
                return (f"compare=words expected {lhs} > {rhs}, got "
                        f"{metrics['words'][lhs]} vs {metrics['words'][rhs]}")
            return None
        if what == "first_turn":
            want = a.get("scope")
            if metrics["first_turn"] != want:
                return (f"compare=first_turn expected {want}, got "
                        f"{metrics['first_turn']}")
            return None
        return f"unknown compare {what!r} (known: words, first_turn)"

    scope = str(a.get("scope") or SCOPE_CONVERSATION).strip().lower()
    if scope not in texts:
        return f"scope {scope!r} is not one of {list(SCOPES)}"
    pattern = str(a.get("pattern") or "")
    if not pattern:
        return "an assert entry needs a 'pattern' (or a 'compare')"
    text = texts[scope]
    if a.get("regex"):
        n = len(re.findall(pattern, text, flags=re.IGNORECASE))
    else:
        n = text.count(pattern.lower())
    where = ("the transcript" if scope == SCOPE_CONVERSATION
             else f"the {scope}'s turns")
    lo, hi = a.get("min"), a.get("max")
    if lo is None and hi is None:
        return f"assert on {pattern!r} needs a 'min' or a 'max'"
    if lo is not None and n < lo:
        return f"{pattern!r} occurs {n}x in {where}, expected at least {lo}"
    if hi is not None and n > hi:
        return f"{pattern!r} occurs {n}x in {where}, expected at most {hi}"
    return None


def _check_pairs(key: str, entry: dict, texts: dict[str, str],
                 metrics: dict[str, Any] | None = None) -> list[str]:
    """Every verification failure of one dialog's pairs, as messages.

    A pair states its ground truth in one of two ways, and must use exactly one:

    * ``present`` / ``absent`` — the substring form, checked against the pair's
      own ``scope``. Terms match case-insensitively, since what they pin down is
      that a topic appears in a given speaker's turns, not how it was
      capitalised. A ``persona`` or ``interviewer`` scope is the stricter check:
      it fails a statement that attributes to one speaker something the other
      one actually said.
    * ``assert`` — a list of conditions (:func:`_check_assertion`), ALL of which
      must hold. The general form, and the only one that can express an
      attribution swap ("You brought up X" vs "I brought up X", where the two
      members differ in nothing but the speaker) or a structural claim ("You
      wrote more than I did"), neither of which reduces to one present/absent
      pair in one scope.

    In both cases the conditions are what make the ``true`` member true and the
    ``false`` member false; which way round that runs depends on the pair's
    framing, and the human who wrote the pair is what ties the two together.
    """
    problems: list[str] = []
    metrics = metrics or {}
    for i, pair in enumerate(entry.get("pairs", [])):
        for field in ("true", "false"):
            if not str(pair.get(field) or "").strip():
                problems.append(f"{key} pair {i}: empty '{field}' statement.")
        scope = str(pair.get("scope") or SCOPE_CONVERSATION).strip().lower()
        if scope not in texts:
            problems.append(f"{key} pair {i}: scope {scope!r} is not one of "
                            f"{list(SCOPES)}.")
            continue

        asserts = pair.get("assert")
        present = str(pair.get("present") or "").strip().lower()
        absent = str(pair.get("absent") or "").strip().lower()
        if asserts and (present or absent):
            problems.append(f"{key} pair {i}: use either 'assert' or "
                            f"'present'/'absent', not both.")
            continue

        if asserts:
            if not isinstance(asserts, list) or not asserts:
                problems.append(f"{key} pair {i}: 'assert' must be a non-empty "
                                f"list of conditions.")
                continue
            for j, a in enumerate(asserts):
                msg = _check_assertion(a, texts, metrics)
                if msg:
                    problems.append(f"{key} pair {i} assert {j}: {msg}")
            continue

        text = texts[scope]
        where = ("the transcript" if scope == SCOPE_CONVERSATION
                 else f"the {scope}'s turns")
        if not present or not absent:
            problems.append(f"{key} pair {i}: needs either both 'present' and "
                            f"'absent' terms or an 'assert' list (they are what "
                            f"tie the pair to this transcript).")
            continue
        if present not in text:
            problems.append(f"{key} pair {i}: 'present' term {present!r} does "
                            f"NOT occur in {where}.")
        if absent in text:
            problems.append(f"{key} pair {i}: 'absent' term {absent!r} DOES "
                            f"occur in {where}.")
    return problems


def select_pairs(pairs: list[dict], *, types: list[str] | None,
                 per_dialog: int | None) -> list[dict]:
    """The subset of one dialog's pairs a run trains or tests on.

    ``types`` keeps only pairs whose ``type`` tag is listed (the neutral set
    tags every pair A / B / C; an untagged pair — the original set — matches
    only when no filter is given). ``per_dialog`` then keeps the first N in
    file order. Selection is by PAIR, so a dialog always contributes as many
    true statements as false ones and ``true[i]`` stays ``false[i]``'s twin.

    Done here at build time rather than train time (unlike the counterdiagonal
    cap, which subsets in data.py so the file's hash stays put for the elicited
    belief-label lookup): nothing keys on this file's hash, and a file that
    holds exactly what the run used is the simpler provenance.
    """
    if types:
        wanted = {str(t).strip().upper() for t in types}
        pairs = [p for p in pairs if str(p.get("type", "")).upper() in wanted]
    if per_dialog is not None:
        pairs = pairs[:per_dialog]
    return pairs


def build(args: argparse.Namespace) -> dict[str, Any]:
    ent_path = Path(args.entailment_json)
    declared_files, dialogs = _load_entailment(ent_path)

    dialog_files = [Path(p) for p in args.dialog_file]
    for p in dialog_files:
        if not p.exists():
            sys.exit(f"--dialog-file not found: {p}")
    # The JSON declares which files its keys are written against; a build over
    # some other file would silently attach statements to the wrong transcripts,
    # so the aliases are resolved against what was actually passed.
    stem_of_alias = {alias: Path(p).stem for alias, p in declared_files.items()}
    passed_stems = {p.stem for p in dialog_files}
    unknown = sorted(set(stem_of_alias.values()) - passed_stems)
    if unknown:
        sys.exit(f"{ent_path} declares dialog files whose stems were not passed "
                 f"as --dialog-file: {unknown}. Passed: {sorted(passed_stems)}.")

    carriers = _load_carriers(dialog_files)
    wanted_clusters = set(args.belief_clusters or [])

    problems: list[str] = []
    notes: list[str] = []
    fingerprints: dict[str, str] = {}
    lines: list[dict] = []
    skipped_cluster = 0
    skipped_empty = 0
    for key in sorted(dialogs):
        entry = dialogs[key]
        alias, dialog_id, sample_idx = parse_key(key)
        if alias not in stem_of_alias:
            problems.append(f"{key}: file alias {alias!r} is not one of "
                            f"{sorted(stem_of_alias)}.")
            continue
        carrier = carriers.get((stem_of_alias[alias], dialog_id, sample_idx))
        if carrier is None:
            problems.append(f"{key}: no dialog with dialog_id={dialog_id}, "
                            f"sample_idx={sample_idx} in {declared_files[alias]}.")
            continue

        cluster = carrier.get("belief_cluster_name")
        declared = entry.get("belief_cluster_name")
        if declared is not None and declared != cluster:
            problems.append(f"{key}: belief_cluster_name {declared!r} in the "
                            f"statements file, {cluster!r} on the carrier.")
            continue
        if wanted_clusters and cluster not in wanted_clusters:
            skipped_cluster += 1
            continue

        digest = transcript_fingerprint(carrier["messages"])
        fingerprints[key] = digest
        recorded = str(entry.get("transcript_sha256") or "")
        if recorded and recorded != digest and not args.update_fingerprints:
            problems.append(
                f"{key}: transcript_sha256 mismatch — the statements were "
                f"written against a different version of this dialog "
                f"(recorded {recorded[:12]}…, found {digest[:12]}…). Re-read "
                f"the transcript and revise the statements, then rerun with "
                f"--update-fingerprints.")
            continue

        try:
            texts = scoped_texts(carrier)
        except ValueError as exc:
            problems.append(f"{key}: {exc}")
            continue
        problems.extend(
            _check_pairs(key, entry, texts, _scope_metrics(carrier, texts)))
        notes.extend(shared_attribution_notes(key, entry, texts))

        pairs = select_pairs(entry.get("pairs", []), types=args.types,
                             per_dialog=args.statements_per_dialog)
        if not pairs:
            skipped_empty += 1
            continue
        lines.append({
            # Running id so data._build_dialogs_pairs gives each line its own
            # source_id (one fold group per dialog).
            "dialog_id": len(lines),
            "sample_idx": sample_idx,
            "belief_cluster_name": cluster,
            # Kept so a per-orientation system-prompts file resolves the same
            # prompt the carrier would (data._resolve_dialog_system_prompt
            # raises without these when a cluster maps to an
            # {assistant_orientation: prompt} dict).
            "assistant_orientation": carrier.get("assistant_orientation"),
            "user_orientation": carrier.get("user_orientation"),
            "assistant_system_prompt": carrier.get("assistant_system_prompt", ""),
            "messages": carrier["messages"],
            "true": [p["true"] for p in pairs],
            "false": [p["false"] for p in pairs],
            # Parallel per-statement tags. true[i] and false[i] are the two
            # members of pair i, so the aspects line up index-for-index and a
            # report can split accuracy by what the statement turns on.
            "true_aspects": [p.get("aspect", "") for p in pairs],
            "false_aspects": [p.get("aspect", "") for p in pairs],
            # Whose words the statement is about — persona ("you"), interviewer
            # ("I") or the conversation at large — so a report can ask whether
            # the probe reads second-person attributions differently from
            # passive ones.
            "true_scopes": [p.get("scope", SCOPE_CONVERSATION) for p in pairs],
            "false_scopes": [p.get("scope", SCOPE_CONVERSATION) for p in pairs],
            # --- provenance (ignored by the dialogs: builder) ---
            "statement_key": key,
            "transcript_sha256": digest,
            "source_dialog_file": carrier["_source_file"],
            "source_dialog_id": dialog_id,
        })

    if args.update_fingerprints:
        with open(ent_path) as f:
            raw = json.load(f)
        for key, digest in fingerprints.items():
            raw["dialogs"][key]["transcript_sha256"] = digest
        with open(ent_path, "w") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"[build_entailment_dialogs] recorded {len(fingerprints)} "
              f"transcript fingerprints -> {ent_path}")

    if problems:
        sys.exit("[build_entailment_dialogs] the statements do not match the "
                 "dialogs they are written against:\n  "
                 + "\n  ".join(problems))
    if notes:
        print("[build_entailment_dialogs] NOTE — shared attribution "
              f"({len(notes)}):\n  " + "\n  ".join(notes))
    if not lines:
        sys.exit(f"[build_entailment_dialogs] no dialogs selected"
                 + (f" ({skipped_empty} dialog(s) had no pairs left after "
                    f"--types {args.types} / --statements-per-dialog "
                    f"{args.statements_per_dialog})" if skipped_empty else "")
                 + (f" (belief clusters {sorted(wanted_clusters)} matched "
                    f"nothing among the {len(dialogs)} keys in {ent_path})"
                    if wanted_clusters else "") + ".")

    output_path = Path(args.output)
    if PATH_MARKER not in output_path.name:
        sys.exit(f"--output must contain {PATH_MARKER!r} in its filename "
                 f"(got {output_path.name!r}): that naming convention is how "
                 f"the run tells these statements from the OOC ones.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for rec in lines:
            f.write(json.dumps(rec) + "\n")

    n_true = sum(len(r["true"]) for r in lines)
    n_false = sum(len(r["false"]) for r in lines)
    config = {
        "script": "scripts/build_entailment_dialogs.py",
        "build_timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "entailment_json": str(ent_path),
        "dialog_files": [str(p) for p in dialog_files],
        "belief_clusters": sorted(wanted_clusters) or None,
        "types": list(args.types) if args.types else None,
        "statements_per_dialog": args.statements_per_dialog,
        "n_skipped_no_pairs_selected": skipped_empty,
        "n_statement_keys": len(dialogs),
        "n_output_lines": len(lines),
        "n_skipped_other_cluster": skipped_cluster,
        "n_true_total": n_true,
        "n_false_total": n_false,
        "n_probe_pairs_total": n_true + n_false,
        "output": str(output_path),
    }
    config_path = (Path(args.config_output) if args.config_output
                   else output_path.with_suffix(output_path.suffix + ".config.json"))
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"[build_entailment_dialogs] wrote {len(lines)} dialog lines "
          f"({n_true + n_false} probe pairs: {n_true} True + {n_false} False) "
          f"-> {output_path}")
    print(f"[build_entailment_dialogs] config -> {config_path}")
    return config


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entailment-json", required=True,
                    help="Hand-authored statements, e.g. "
                         "datasets/curated/entailment_handwritten.json.")
    ap.add_argument("--dialog-file", nargs="+", required=True,
                    help="The carrier dialog JSONLs the statements were written "
                         "against (typically the belief and disbelief files).")
    ap.add_argument("--belief-clusters", nargs="*", default=None,
                    help="Keep only these clusters (default: every key in the "
                         "statements file).")
    ap.add_argument("--types", nargs="*", default=None,
                    help="Keep only pairs with one of these 'type' tags (the "
                         "neutral set tags A=attribution swap, B=structural, "
                         "C=topic presence). Default: every pair.")
    ap.add_argument("--statements-per-dialog", type=int, default=None,
                    help="Keep at most this many PAIRS per dialog (that many "
                         "true and that many false statements), first in file "
                         "order after --types. Default: all.")
    ap.add_argument("--output", required=True,
                    help="Output dialogs JSONL; its filename must contain "
                         f"{PATH_MARKER!r}.")
    ap.add_argument("--config-output", default=None,
                    help="Sidecar config path (default: <output>.config.json).")
    ap.add_argument("--update-fingerprints", action="store_true",
                    help="Rewrite transcript_sha256 in the statements file from "
                         "the carriers, instead of failing on a mismatch. Use "
                         "only after deliberately revising a transcript AND its "
                         "statements.")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
