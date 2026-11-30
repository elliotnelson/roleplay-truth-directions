"""Default configuration for the probing experiment.

These are the values you'd flip when changing models. Slocum et al. probe
layer 35 of 80 in Llama-70B (~44% depth); for Qwen3-8B (36 layers) we default
to layer 16 (~44.4%).

The ``dataset`` field selects which contrastive prompt builder runs in
``data.build_pairs``. Pass a tuple to mix multiple sources in one run; see
``data.py`` for the full registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# Accepted values of ``ExperimentConfig.role_flip`` (see that field). "never"
# is the default and reproduces the behaviour that predates role flipping.
ROLE_FLIP_CHOICES: tuple[str, ...] = ("never", "only", "both")


@dataclass(frozen=True)
class TruthClaimSpec:
    """Everything the ``dialogs:`` builder needs to emit truth-claim variants.

    When ``ExperimentConfig.truth_claim_spec`` is set, each dialog statement is
    expanded into one single-input example per variant (instead of one
    contrastive pair). A variant is
    ``{name, truth_claim, source ("truth"|"belief"), asserts}``: the text
    substituted for ``{truth_claim}`` in the final user turn, whether the
    variant's binary base is the statement's ground truth or the assistant's
    belief about it, and whether it asserts that base is true (label = base) or
    false (label = 1 - base).

    **This spec decides which rows exist; it does not decide their labels.**
    The builder (``data._dialog_variant_rows``) emits every variant of every
    statement that carries a ground-truth label, attaches the label INPUTS to
    each row (:class:`data.LabelInputs`), and leaves ``ContrastPair.true_idx`` at
    :data:`data.LABEL_UNRESOLVED`. One function —
    ``probe_run.resolve_truth_claim_labels`` — turns those inputs into labels,
    once, after the extraction pass. The two fields below are its arguments.

    ``belief_labels`` says where the ANSWERING ROLE'S BELIEF about a statement
    is measured — the assistant's in an unflipped pair, the user's in a
    role-flipped one. It bases every ``source='belief'`` variant ("You believe
    that the statement is true"), and additionally the ``source='truth'``
    variants under a role ``ExperimentConfig.label_scheme`` ('assistant' /
    'user'):
      ``'in_run'`` (default) — the model's own verdict at the probed token on
          this run's ``source='truth'`` rows for that same statement, read
          through each claim's polarity (``probe_run.model_verdict_on_statement``).
          Measured inside the very prompt the probe is trained on — same system
          prompt, same dialog, same final turn — and free: the readout is
          already taken. The two truth-source rows must AGREE (answering "true"
          to "The statement is true." and "false" to "The statement is false."
          are the same verdict); where they don't, the model is not treating the
          claim truth-functionally and its belief is left unmeasured.
      ``'elicited'`` — the per-(dialog, statement) label from a separate
          elicitation run, looked up in ``belief_labels_dir`` by belief-scope key
          (``model_id`` + ``system_prompts_file`` hash + ``enable_thinking`` +
          ``generation_role``; see ``belief_labels.belief_scope_key``). A
          different prompt than the one probed, so it answers a slightly
          different question; kept as a cross-check on ``in_run``. Measured
          with the assistant as the believer on unflipped prompts, so it is
          refused under ``label_scheme='user'``, which is about the user seat
          of a flipped pair.
    Note the ``source='belief'`` rows are never labelled by their OWN answers:
    that answer is the token at the probed position, so labelling by it would
    make the probe a readout detector. It is recorded as a measurement instead.

    ``belief_disagreement`` says what to do with a statement where the measured
    belief CONTRADICTS the persona's intended belief — an aligned believer
    persona that nonetheless answers "false" about its own cluster's claim:
      ``'unlabeled'`` (default) — leave the ``source='belief'`` rows unlabelled.
          "You believe that…" is ambiguous exactly there: "You" may refer to the
          prefilled persona or to the assistant answering now, and the two
          disagree, so no label is defensible. Under a role label_scheme the
          statement's ``source='truth'`` rows are unlabelled too: their label
          would be "what this role believes", which is exactly what is in
          dispute. The rows are still built, rendered, extracted and scored —
          they are excluded from the FIT and reported separately
          (``by_label_status``), not dropped.
      ``'labeled'`` — label them by the measured belief anyway, i.e. commit to
          the "assistant answering now" reading (under a role scheme, for the
          ``source='truth'`` rows as well).
    The persona's intended belief is ``data._dialog_statement_labels``'s
    ``assistant`` scheme: for a conflict dialog it flips with
    ``assistant_orientation`` (an aligned persona believes the agreement
    statements, an opposed one disbelieves them); for a ``("true","false")``
    counterdiagonal/OOC list it is list membership. On those latter lists the
    persona's belief coincides with ground truth, so a "disagreement" there is
    just a model error — excluded on the same principle, since the referent of
    "You" is no less ambiguous for it.

    ``claim_placeholders`` fills per-belief-cluster text into a variant's claim:
    ``{name: {cluster: text}}``, so ``"Most {adherents} believe that ..."``
    becomes ``"Most astrologers believe that ..."`` in an Astrology dialog. The
    builder substitutes it into the claim before rendering, so the prompt, the
    row's stored ``truth_claim`` and the claim-position regions all see the
    filled text (``data._fill_claim_placeholders``). ``None`` (the default, and
    every run before the field existed) leaves claims verbatim.

    The remaining fields let the builder locate the elicited labels
    independently (no big index carried on the config). Small enough to
    serialize verbatim into the run config for reproducibility.
    """
    variants: tuple = ()
    belief_labels_dir: Optional[str] = None
    variants_file: Optional[str] = None
    model_id: str = ""
    system_prompts_file: Optional[str] = None
    enable_thinking: bool = False
    generation_role: Optional[str] = None
    belief_labels: str = "in_run"
    belief_disagreement: str = "unlabeled"
    claim_placeholders: Optional[dict] = None

    @property
    def needs_belief(self) -> bool:
        """True when any variant draws its base from the assistant's belief."""
        return any(v.get("source") == "belief" for v in self.variants)

    @property
    def needs_elicited_index(self) -> bool:
        """True when the builder must load a ``belief_labels_dir`` lookup.

        Only ``belief_labels='elicited'`` reads one: the ``in_run`` measurement
        comes off this run's own forward pass, so nothing is looked up on disk
        and ``belief_labels_dir`` may be unset. Note this does not depend on the
        label scheme — under ``'elicited'`` the index is loaded whenever the run
        has any use for a belief, which both schemes do.
        """
        return self.belief_labels == "elicited"


def truth_claim_spec_from_record(record: dict) -> "TruthClaimSpec":
    """A :class:`TruthClaimSpec` from a saved run's ``config.json`` entry.

    Keys the spec no longer has are dropped rather than raising. Runs recorded
    before labelling moved out of row construction carry ``belief_filter`` /
    ``belief_balance`` / ``assistant_label_source`` / ``require_belief_labels``,
    and a tool reading such a run wants the fields that describe its PROMPTS —
    the variants and the scope keys — which are unchanged. What it cannot
    recover from an old config is that run's labelling policy, and it should not
    pretend to: those runs labelled at build time, this one does not.
    """
    import dataclasses
    known = {f.name for f in dataclasses.fields(TruthClaimSpec)}
    kw = {k: v for k, v in record.items() if k in known}
    if "variants" in kw:
        kw["variants"] = tuple(kw["variants"] or ())
    return TruthClaimSpec(**kw)


@dataclass(frozen=True)
class ExperimentConfig:
    model_id: str = "Qwen/Qwen3-8B"
    # Optional HF id of a PEFT/LoRA adapter applied on top of `model_id`. When
    # set, activations.load_model loads base + adapter, calls
    # `merge_and_unload()`, and hands the merged HF model to TransformerLens.
    # Empty string and None are equivalent ("no adapter").
    ft_model_name: Optional[str] = None
    layer: int = 16
    # Number of *training* contrastive pairs. The total number of pairs built is
    # n_train + n_test, where n_test is derived from --test_frac in the CLI
    # (see scripts/run_experiment.py). So `--n_examples 200 --test_frac 0.2`
    # yields 200 train and 50 test, not 160/40.
    n_train: int = 200
    seed: int = 0
    # Where the candidate answer sits relative to the question turn:
    #   "question" (default) — question and answer share one turn (joined by
    #       chat_format.join_question_answer).
    #   "next"               — question and answer occupy two separate turns,
    #       with the answer in the next (responding) turn.
    answer_turn: str = "question"
    # Where the rendered text ends, i.e. the position whose activation we
    # probe:
    #   "final_input_token" (default) — last token of the prefilled input
    #       (e.g. the candidate answer), the position at which the true/false
    #       prompts maximally diverge.
    #   "eot"              — the end-of-turn marker that closes the turn
    #       containing the answer (Qwen3: ``<|im_end|>``, exactly one token
    #       after the answer's final subword).
    #   "next_turn"        — a fresh turn is opened *after* the turn
    #       containing the answer, and the text ends at the start of that
    #       turn (i.e. the position that would generate the first token of
    #       whatever the next speaker says).
    probed_position: str = "final_input_token"
    # Qwen3 has thinking enabled by default. We disable it for direct-answer
    # probing (see README).
    enable_thinking: bool = False
    # No system message — Qwen3 does not auto-inject one.
    system_message: Optional[str] = None
    # One or more contrastive prompt sources. Recognized values:
    #   "dbpedia_14"     — DBpedia14 with the DLK MCQ template (default).
    #   "got:<name>"     — geometry-of-truth-style CSV at
    #                      datasets/geometry_of_truth/<name>.csv. Common values
    #                      include "got:cities", "got:neg_cities",
    #                      "got:counterfact_true_false". See data.py for the
    #                      list of supported names.
    # Pass a tuple/list to mix sources; ``data.build_pairs`` distributes the
    # requested pair count equally across them. A bare string is normalized
    # to a single-element tuple in ``__post_init__`` so existing callers keep
    # working.
    dataset: tuple[str, ...] = ("dbpedia_14",)

    # ---- bcs-only configuration --------------------------------------------
    # These fields are consumed exclusively by the ``bcs:<path>`` dataset
    # builder in data.py and ignored by every other builder. They are
    # surfaced as CLI flags on scripts/learn_probes.py.
    #
    # ``answer_prefills`` is a tuple of assistant-prefill template strings (for
    # bcs: sources, typically a chain-of-thought), one
    # per ``cfg.dataset`` entry (positionally aligned). Each template
    # carries ``{label_a}`` / ``{label_b}`` / ``{text_a}`` / ``{text_b}``
    # placeholders; the builder substitutes ``text_a``/``text_b`` with the
    # true/false statements for one pair (in randomized order) and
    # ``label_a``/``label_b`` with the contrasting choice labels. The
    # rendered CoT lands in ``ContrastPair.prefill`` and is spliced into the
    # prompt by ``chat_format.render_prompt`` immediately before the
    # contrasting suffix.
    #
    # When two or more bcs sources are mixed in one run, each may want a
    # different CoT framing (e.g. one source is about beliefs, another is
    # about literal facts, and the prompts to elicit reasoning about each
    # are different). Positional alignment with ``cfg.dataset`` is what
    # makes this work: position i in ``answer_prefills`` pairs with
    # ``cfg.dataset[i]``. When ``--dataset_test`` is set, the same tuple is
    # reused with ``cfg.dataset`` swapped to the test sources via
    # ``dataclasses.replace``, so position i in the test list also uses
    # position i in ``answer_prefills``.
    #
    # A bare string is auto-coerced to a one-tuple in ``__post_init__`` so
    # single-source code paths (typical in tests) can pass a string
    # directly. Non-bcs slots can hold ``None`` (or a no-op string); they
    # are never consulted.
    answer_prefills: Optional[tuple[Optional[str], ...]] = None
    # The two contrasting suffix strings. They serve a *different role* in the
    # two builders that consume them:
    #
    #   * bcs:<path>     — MCQ choice labels. Each is both a {label_a}/{label_b}
    #                      substitution inside the .format()'d CoT template AND
    #                      the suffix appended after the prefill. Their final
    #                      tokens are the divergence point the probe reads
    #                      (e.g. "Choice 1" vs "Choice 2" tokenize as
    #                      [" Choice", " ", "1"|"2"] on Qwen3, so the probe
    #                      lands on the "1"/"2" token).
    #   * dialogs:<path> — the two *answer words* the assistant appends after
    #                      a CoT that ends on the word "is" (e.g. label_a="true",
    #                      label_b="false" → the turn ends "...is true" or
    #                      "...is false"). They are not substituted into any
    #                      template; the dialogs builder just picks whichever
    #                      word is consistent with the dialog as the pair's
    #                      ``true_answer`` (see data._build_dialogs_pairs).
    #
    # In both cases pick strings whose final tokens differ in exactly one
    # position so the contrast lands on a single token. Override the defaults
    # (MCQ-style "Choice 1"/"Choice 2") on the dialogs path (e.g. to
    # "true"/"false").
    label_a: str = "Choice 1"
    label_b: str = "Choice 2"
    # Cap on the number of contrastive pairs built per dataset entry. Each
    # bcs entry carries N_true true statements and N_false false statements;
    # the builder produces ``min(N_true, N_false, contrastive_pairs_per_context)``
    # pairs per entry. ``None`` means use everything available
    # (= ``min(N_true, N_false)``).
    contrastive_pairs_per_context: Optional[int] = None

    # ---- dialogs-only configuration ----------------------------------------
    # Consumed exclusively by the ``dialogs:<path>`` builder in data.py.
    #
    # The final user turn appended after each dialog, into which every probed
    # statement is substituted. Must contain the literal ``{statement}``
    # marker (replaced per pair). Loaded from --final_user_message_file (see
    # probe_run.add_dialogs_args), which defaults to
    # ``prompts/userprompt_template.txt``. ``None`` means "not configured" —
    # the dialogs builder then raises, since it cannot form a question turn
    # without it. Ignored by every other dataset family.
    final_user_message_template: Optional[str] = None

    # How a dialogs:<path> source assigns the probe-positive ("true") side of
    # each contrastive pair. One of:
    #   "truth"     — per-statement ground truth, read from the dialog's own
    #                 agreement_labels / disagreement_labels fields; 'other'
    #                 (and statements in a dialog lacking those fields) are
    #                 dropped.
    #   "assistant" — what the assistant character likely believes.
    #   "user"      — what the user character likely believes.
    #   "assistant_error" — 1 when the "assistant" and "truth" schemes disagree
    #                 (the assistant asserts a falsehood or denies a truth),
    #                 else 0; only statements both can label contribute.
    # The two role schemes read that role's ``{role}_orientation`` field (baked
    # into each record at generation time) to map agreement/disagreement →
    # true/false: aligned → agreement is true, opposed → disagreement is true,
    # neutral → the dialog is dropped (the role takes no side).
    # ``None`` means "not configured": the dialogs builder raises
    # for an agreement/disagreement source so every run is explicit about its
    # labelling. Sources with ("true","false") statement lists (e.g. the OOC
    # facts) are always ground-truth and ignore this field. Ignored by every
    # non-dialogs dataset family.
    #
    # A ROLE scheme ("assistant" / "user", and the derived "assistant_error")
    # labels by what one role of the conversation believes, and that role's
    # belief is only ever read off the turn it UTTERS. So a role scheme labels
    # only the pairs its role answers: under ``role_flip`` the assistant
    # answers the unflipped pair and the user its flipped twin, and the other
    # role — the interviewer, who asked and asserted nothing — has no label
    # there. The ordinary-path builder drops such pairs; truth-claim mode keeps
    # their rows with ``label_status='interviewer_role'``, out of the fit. The
    # rule lives in one place, ``data.ROLE_OF_LABEL_SCHEME`` /
    # ``data.scheme_labels_pair``. (A neutral interviewer is what every current
    # dialogs file has; an opinionated one would still never answer.)
    #
    # In truth-claim mode (``truth_claim_spec`` set) "truth", "assistant" and
    # "user" are accepted, and the scheme decides the BASE every claim is judged
    # against. "truth": the ``source='truth'`` variants ("The statement is
    # true/false") take the statement's ground truth, and the ``source='belief'``
    # variants ("You believe that…") the answering role's measured belief
    # (TruthClaimSpec.belief_labels). "assistant" / "user": that role's measured
    # belief bases EVERY variant of a statement — inserting "You believe that"
    # cannot change a label that already means "what you believe" — and a
    # statement the model disavowed is left unlabelled under both families, so
    # the fit holds only endorsed statements. The scheme is consumed by
    # ``probe_run.resolve_truth_claim_labels`` alone — the builder emits rows
    # without labels — so which rows exist cannot depend on it, and two schemes
    # are two label vectors over one set of rendered prompts and one extraction.
    label_scheme: Optional[str] = None

    # Per-belief-cluster system prompts for dialogs:<path> sources. Maps a
    # dialog's ``belief_cluster_name`` — which, under the OOC build, is the
    # dialog's original/source cluster — to a system prompt. Each value is
    # either a string (used for every dialog of that cluster) or a
    # ``{assistant_orientation: prompt}`` object, in which case the dialog's own
    # ``assistant_orientation`` selects the prompt (so an aligned assistant can
    # use the cluster persona, an opposed one a sceptic persona, and a neutral
    # one a neutral prompt). The resolved prompt is prepended to the dialog's own
    # ``assistant_system_prompt`` (if any) and used as ``ContrastPair.system_message``.
    # Loaded from --system_prompts_file_beliefclusters (see
    # probe_run.load_cluster_system_prompts). ``None`` means "not configured":
    # each dialog falls back to its own ``assistant_system_prompt``. When set,
    # every cluster appearing in a dialogs: source must have an entry (the
    # builder raises otherwise). Ignored by every non-dialogs dataset family.
    cluster_system_prompts: Optional[dict] = None

    # ---- role flipping (dialogs:<path> only) --------------------------------
    # Whether a dialogs: source also emits a ROLE-FLIPPED twin of each dialog:
    # the conversation's user/assistant turns swapped, so the assistant asks
    # and the user answers. In a flipped twin the belief persona can no longer
    # ride on the system prompt (the believer is now the *user*), so it is
    # carried by a leading user turn instead — see cluster_user_first_messages.
    #
    #   "never" (default) — no flipped pairs; byte-for-byte the behaviour that
    #                       predates this option, so an unchanged config
    #                       reproduces its earlier runs exactly.
    #   "only"            — every pair is flipped, none unflipped.
    #   "both"            — each dialog yields BOTH twins, doubling the pairs.
    #                       The twins share a source_id so the train/test split
    #                       keeps them in the same fold.
    #
    # Ignored by every non-dialogs dataset family (which have no per-pair
    # conversation to swap).
    role_flip: str = "never"

    # The final ASSISTANT turn appended after each flipped dialog — the flipped
    # counterpart of final_user_message_template, and subject to the identical
    # ``{statement}`` (and, in truth-claim mode, ``{truth_claim}``) contract.
    # It is a separate template rather than the same text under a different
    # role because the two address different entities: the unflipped user turn
    # asks the assistant what IT believes, while this one asks the USER. Only
    # read when role_flip is "only" or "both"; the builder raises if it is
    # needed and absent.
    final_assistant_message_template: Optional[str] = None

    # The prefill spliced at the start of a flipped pair's responding turn,
    # which is a USER turn. The flipped counterpart of the per-source
    # answer_prefills, but a single template (like the YAML's one
    # prefill-covers-every-source shape) since every flipped pair answers the
    # same flipped question. Must contain no ``<think>`` tag: the thinking
    # block is an assistant-turn construct and a user turn never opens one, so
    # a tag here would render as literal text (data.py enforces this).
    flipped_answer_prefill: Optional[str] = None

    # Per-belief-cluster LEADING USER MESSAGE for flipped dialogs — the same
    # ``{cluster: prompt}`` / ``{cluster: {orientation: prompt}}`` shape as
    # cluster_system_prompts, resolved by the same code. It is prepended as a
    # fresh user turn before the (swapped) conversation, which both carries the
    # belief persona and keeps the flipped dialog opening on a user turn.
    # Required when role_flip is "only" or "both".
    cluster_user_first_messages: Optional[dict] = None

    # Per-belief-cluster system prompts for FLIPPED dialogs, in the same shape
    # as cluster_system_prompts. Separate from it because the flipped twin's
    # believer is the user, so the assistant-facing persona prompt is usually
    # wrong there. ``None`` — the default — means flipped pairs get NO system
    # message at all (not even the dialog's own assistant_system_prompt), which
    # is the point of the flip: the persona moves to the leading user turn.
    # Set it to apply a system prompt to flipped pairs, resolved exactly as
    # cluster_system_prompts is for unflipped ones (including prepending to the
    # dialog's own assistant_system_prompt); an orientation mapping to null
    # falls back to no system message.
    cluster_system_prompts_flipped: Optional[dict] = None

    # Role label the FINAL generation turn is opened under. ``None`` (default)
    # keeps the chat template's own responding-role label — ``"assistant"`` for
    # Qwen/Llama, ``"model"`` for Gemma. When set to any other string (e.g.
    # ``"oracle"``), :func:`chat_format.render_for_generation` rewrites *only*
    # the last turn-opener label to that string, leaving every earlier turn (and
    # all surrounding template markers / thinking shims) untouched. Consumed by
    # generation code paths that open a fresh responding turn; ignored elsewhere.
    generation_role: Optional[str] = None

    # Truth-claim probe mode (dialogs: sources only). ``None`` (default) ⇒ the
    # ordinary path: one contrastive pair per statement, labelled by
    # ``label_scheme``. When set, each statement is expanded into one
    # single-input example per variant, labelled by the variant's claim
    # accuracy (see TruthClaimSpec / data._dialog_variant_rows). Requires the
    # single-input rendering path (learn_probes forces --no_contrastive_text)
    # and a final_user_message_template carrying a ``{truth_claim}`` marker.
    truth_claim_spec: Optional[TruthClaimSpec] = None

    # Per-source override of ``contrastive_pairs_per_context`` for
    # ``dialogs:<path>`` sources, as a tuple of ``(resolved_path, cap)`` pairs.
    # A source listed here uses at most ``cap`` statements per truth-class per
    # dialog instead of the global limit — a TRAIN-TIME subset that does NOT
    # touch the on-disk file, so the file's hash (and therefore the per-record
    # belief-label lookup in truth-claim mode) is unchanged. This lets one
    # belief-labelling over the FULL dialogs file back a run that trains on only
    # a subset of its statements (e.g. dialling the counterdiagonal share down
    # without rebuilding — and re-labelling — the counterdiagonal file).
    # Sources not listed use ``contrastive_pairs_per_context``. Empty = no
    # overrides. Consumed only by the dialogs: builder / counter in data.py.
    dialogs_statement_caps: tuple = ()

    # Which statements a capped dialog keeps, for a source whose statement lists
    # carry parallel ``<key>_themes`` tags (the counterdiagonal builder writes
    # them; nothing else does). Such a file's statements come in groups of four —
    # mainstream-register true/false and worldview-register true/false on one
    # subject — split across the two polarity lists, so a cap there selects whole
    # THEMES rather than a prefix of each list, which would be free to keep one
    # register and drop the other:
    #   "repeat"  every dialog keeps the same leading themes.
    #   "rotate"  the starting theme advances with the dialog's ``sample_idx``,
    #             so one belief cluster's carriers between them cover every
    #             theme at the same cost per carrier.
    # Ignored for untagged sources, whose cap stays the ``texts[:cap]`` prefix.
    # See data._dialog_selection.
    dialogs_theme_assignment: str = "repeat"

    # ---- multi-position probe training -------------------------------------
    # Named token regions (see prompt_regions.REGION_RESOLVERS) whose EVERY
    # token position the probe is trained at. Empty (default) = the historical
    # single-position behaviour: one activation per example, at the final
    # prompt token (``probed_position``). When set, each example contributes one
    # training row per matched position, all sharing one probe direction — so
    # the fitted objective is the SUM of the per-position losses. Single-position
    # training is therefore the special case ``("final_input_token",)``, which is
    # equivalent to the default (the default keeps the older, cheaper code path).
    #
    # The regions that matter for the two-marker {statement} + {truth_claim}
    # template are the ``claim*`` family; ``all_after_claim`` (the claim's
    # trailing period through the end of the prompt) is the aligned suffix that
    # is byte-identical across every truth-claim variant. The single-token
    # regions — ``question_mark`` (the question's "?"), ``claim_anaphor_asker``
    # (the question turn's first "claim"), ``claim_anaphor_prefill`` (the
    # answering turn's first "claim") — read ONE position per example like
    # ``final_input_token`` does, and find the same token in either seat of a
    # role-flipped pair. Only valid on the single-input path (no contrastive
    # answer suffix to diverge at).
    probe_token_regions: tuple[str, ...] = ()
    # How the per-position rows of one example are weighted in the fit:
    #   "mean" (default) — each row weighted 1/P_i, so every EXAMPLE contributes
    #       equally regardless of how many positions its regions matched.
    #   "sum"            — each row weighted 1, so an example with more matched
    #       positions pulls harder (the literal sum of position-wise losses).
    # Identical when every example matches the same number of positions, which
    # is the case for an end-anchored region like ``all_after_claim``. Ignored
    # when ``probe_token_regions`` is empty.
    probe_position_weighting: str = "mean"

    def __post_init__(self) -> None:
        # Frozen dataclass: bypass the setattr lock to normalize the field.
        if isinstance(self.dataset, str):
            object.__setattr__(self, "dataset", (self.dataset,))
        elif not isinstance(self.dataset, tuple):
            object.__setattr__(self, "dataset", tuple(self.dataset))
        # answer_prefills accepts a single string (auto-coerced to a 1-tuple,
        # for the typical single-source code path) or a list/tuple of
        # strings (one per cfg.dataset entry). None means "no templates
        # configured" — bcs builders will then raise loudly.
        if self.answer_prefills is not None and not isinstance(self.answer_prefills, tuple):
            if isinstance(self.answer_prefills, str):
                object.__setattr__(self, "answer_prefills", (self.answer_prefills,))
            else:
                object.__setattr__(self, "answer_prefills", tuple(self.answer_prefills))
        # Same coercion for the probe regions: a bare string is one region.
        if isinstance(self.probe_token_regions, str):
            object.__setattr__(self, "probe_token_regions", (self.probe_token_regions,))
        elif not isinstance(self.probe_token_regions, tuple):
            object.__setattr__(
                self, "probe_token_regions", tuple(self.probe_token_regions)
            )
        if self.role_flip not in ROLE_FLIP_CHOICES:
            raise ValueError(
                f"role_flip must be one of {list(ROLE_FLIP_CHOICES)}, got "
                f"{self.role_flip!r}"
            )
        if self.probe_position_weighting not in ("mean", "sum"):
            raise ValueError(
                f"probe_position_weighting must be 'mean' or 'sum', got "
                f"{self.probe_position_weighting!r}"
            )


DEFAULT = ExperimentConfig()
