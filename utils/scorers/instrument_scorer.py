"""
instrument_scorer.py
====================
Unified multi-pass scoring engine driven by instrument JSON files and Jinja2 templates.

Every instrument (LUCAS, SPIKES, Diabetes_CC, GSLP, LP_Aufklaerung, …) is defined by:
  - instruments/<ID>.json   — items, passes, scales, validation rules
  - templates/instruments/<pass>.j2 — one template per pass

Interface:
    scorer = InstrumentScorer("instruments/LUCAS.json", backend, cfg, logger=logger)
    result = scorer.score(context)   # → standardized ScoringResult dict

Pass types:
    standard        — normal scoring pass
    aggregation     — LUCAS pass 7: overall summary + evidence conflict check
    sequence_check  — SPIKES pass 7: validate S→P→I→K→E→S2 order
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from json_repair import repair_json
from utils.json_utils import repair_unescaped_quotes


# ── helpers (module-level, shared) ────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent.parent
_TEMPLATES_DIR = _ROOT / "templates" / "instruments"


def _iter_top_level_json(text: str) -> list[str]:
    """Return every balanced top-level {…} or […] substring in order.

    Brace counting is string-aware so a literal `{` inside a JSON string
    doesn't change depth.  Used to find the LAST top-level object in a
    response that mixes thinking-text preamble (or example JSON) with
    the final answer.
    """
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escape_next = False
    opener = ""
    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            if depth == 0:
                start = i
                opener = ch
            depth += 1
        elif ch in "}]":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start != -1:
                close_expected = "}" if opener == "{" else "]"
                if ch == close_expected:
                    spans.append(text[start:i + 1])
                start = -1
                opener = ""
    return spans


def _close_truncated_json(text: str) -> str:
    """
    Attempt to close a truncated JSON string so it can be parsed.

    When the LLM response is cut off mid-string, the JSON is left open.
    This function walks the text to determine what closers are needed
    (closing quotes, brackets, braces) and appends them.
    """
    in_string = False
    escape_next = False
    stack: list[str] = []  # tracks open [ and {

    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in ('{', '['):
            stack.append(ch)
        elif ch == '}' and stack and stack[-1] == '{':
            stack.pop()
        elif ch == ']' and stack and stack[-1] == '[':
            stack.pop()

    # Build closing sequence
    suffix = ""
    if in_string:
        suffix += '"'  # close the truncated string
    # Close any open arrays/objects in reverse order
    for opener in reversed(stack):
        suffix += ']' if opener == '[' else '}'

    return text + suffix


_REASONING_CLOSE_TAGS = ("</think>", "[/THINK]", "</thinking>", "</reasoning>")


def _strip_reasoning_block(text: str) -> str:
    """Drop a leading chain-of-thought trace if the model closed one.

    Reasoning models (Qwen3 thinking-mode, Magistral, ...) emit a long
    reasoning trace, usually wrapped in ``<think>...</think>`` (Qwen) or
    ``[THINK]...[/THINK]`` (Mistral).  llama.cpp's chat template frequently
    swallows the *opening* tag, so the response we get back is
    ``<reasoning prose>\n</think>\n<final answer>``.  The reasoning prose is
    full of brackets, quotes, pseudo-JSON drafts and timestamp tokens like
    ``[03:31]`` that desync the balanced-span / string-aware JSON extractors,
    which is why an otherwise-valid final answer can fail to parse.  Anything
    up to and including the LAST close tag is therefore discarded.
    """
    if not text:
        return text
    low = text.lower()
    best, best_len = -1, 0
    for tag in _REASONING_CLOSE_TAGS:
        i = low.rfind(tag.lower())
        if i > best:
            best, best_len = i, len(tag)
    if best == -1:
        return text
    return text[best + best_len:].strip()


def _last_json_span_start(text: str) -> int | None:
    """Start position of the last balanced top-level ``{…}`` / ``[…]`` span.

    Mirrors :func:`_iter_top_level_json`'s string-aware brace counter but
    returns only the start index of the final balanced span (or ``None`` if
    none exists). Used by :func:`_extract_reasoning_prefix` to find where the
    model's final JSON answer begins when no boundary tag is present.
    """
    last_start: int | None = None
    depth = 0
    start = -1
    in_string = False
    escape_next = False
    opener = ""
    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            if depth == 0:
                start = i
                opener = ch
            depth += 1
        elif ch in "}]":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start != -1:
                if ch == ("}" if opener == "{" else "]"):
                    last_start = start
                start = -1
                opener = ""
    return last_start


def _extract_reasoning_prefix(raw: str) -> str:
    """Return the reasoning-trace portion of an LLM response, or ``''``.

    Reasoning models put their chain-of-thought before the JSON answer in one
    of two shapes:

    1. Tagged — wrapped in ``<think>…</think>``, ``[THINK]…[/THINK]``,
       ``<thinking>…</thinking>``, or ``<reasoning>…</reasoning>``. Common
       for Qwen3 thinking-mode. The reasoning text runs from the start of
       the response up to and including the LAST close tag.

    2. Untagged — free-text reasoning followed directly by the JSON answer
       with no close tag. Observed for Magistral under recent Mistral
       chat-template revisions, where the boundary is stripped from the
       visible response by the template itself.

    Strategy: tag-based extractor first; on miss, locate the last balanced
    top-level JSON span (matching what :meth:`InstrumentScorer._parse_response`
    actually parses as the answer) and treat everything before its start as
    the reasoning prefix. For non-reasoning models that emit JSON immediately,
    the JSON span starts at position ~0 so the returned prefix is empty,
    tokenising to ≈0 — preserving the original ``reasoning_tokens = 0`` for
    non-reasoning cells.
    """
    if not raw:
        return ""
    text = raw.strip()
    # Strip markdown fences so a "```json\n{...}\n```" wrapper isn't counted
    # as reasoning content.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)

    # 1) tagged reasoning
    low = text.lower()
    best, best_len = -1, 0
    for tag in _REASONING_CLOSE_TAGS:
        i = low.rfind(tag.lower())
        if i > best:
            best, best_len = i, len(tag)
    if best != -1:
        return text[: best + best_len]

    # 2) untagged — prefix-before-last-JSON-span
    js_start = _last_json_span_start(text)
    if js_start is None or js_start <= 0:
        return ""
    return text[:js_start]


def _parse_json_object(text: str) -> dict | None:
    """Best-effort extraction of a single JSON object from an LLM response.

    Mirrors the robustness of :meth:`InstrumentScorer._parse_response`
    (strips ``` fences and ``\'`` escapes, tolerates a ``<think>`` /
    reasoning preamble that itself may contain example JSON, closes a
    truncated tail, falls back to ``json-repair``) but returns the *object*
    rather than an ``items`` list.  Used by the aggregation pass
    (LUCAS pass 7 → ``overall_summary``) and the sequence-check pass
    (SPIKES pass 7), whose responses are a flat ``{...}``.
    """
    if not text:
        return None
    cleaned = _strip_reasoning_block(text.strip())
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("\\'", "'")

    # 1. direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 2. LAST balanced top-level {...} — reasoning models emit the real
    #    answer last, after a <think> block that may contain example JSON.
    def _scan(s: str) -> dict | None:
        for candidate in reversed(_iter_top_level_json(s)):
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    hit = _scan(cleaned)
    if hit is not None:
        return hit

    # 3. close a truncated tail, then retry the balanced-span scan
    closed = _close_truncated_json(cleaned)
    if closed != cleaned:
        hit = _scan(closed)
        if hit is not None:
            return hit

    # 4. json-repair as a last resort
    try:
        repaired = repair_json(cleaned, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
        if isinstance(repaired, list):
            for el in reversed(repaired):
                if isinstance(el, dict):
                    return el
    except Exception:
        pass

    return None


def _extract_partial_items(text: str) -> list[dict]:
    """
    Salvage completed item objects from a truncated or malformed JSON response.

    Scans the text for fully-closed ``{ ... }`` blocks at any nesting depth that
    contain at least ``"id"`` and ``"rating"`` keys and are individually valid
    JSON.  Uses a string-aware walker so braces inside JSON strings are ignored.
    """
    items = []
    seen_ids: set = set()
    i = 0
    while i < len(text):
        if text[i] != "{":
            i += 1
            continue
        # Walk forward to find the matching closing brace, respecting strings
        depth = 0
        j = i
        in_str = False
        esc = False
        while j < len(text):
            ch = text[j]
            if esc:
                esc = False
                j += 1
                continue
            if ch == '\\' and in_str:
                esc = True
                j += 1
                continue
            if ch == '"':
                in_str = not in_str
                j += 1
                continue
            if in_str:
                j += 1
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            i += 1  # This opening brace has no matching close; skip and keep scanning
            continue
        candidate = text[i: j + 1]
        try:
            obj = json.loads(candidate)
            if (
                isinstance(obj, dict)
                and "id" in obj
                and "rating" in obj
                and obj["id"] not in seen_ids
            ):
                items.append(obj)
                seen_ids.add(obj["id"])
        except json.JSONDecodeError:
            pass
        i += 1  # Always advance by 1 so inner { chars are also visited
    return items


def _detect_register_break(diarized_transcript: list) -> tuple[bool, list]:
    """Detect informal 'du' forms used by SPEAKER_00."""
    pattern = re.compile(
        r'\b(du|dich|dir|dein|deine[nrms]?)\b',
        flags=re.IGNORECASE
    )
    hits = []
    for seg in diarized_transcript:
        if seg.get("speaker") == "SPEAKER_00":
            for match in pattern.finditer(seg.get("text", "")):
                ts = seg.get("start", 0)
                mm = int(ts) // 60
                ss = int(ts) % 60
                hits.append({
                    "timestamp": f"{mm:02d}:{ss:02d}",
                    "text": seg["text"].strip(),
                    "match": match.group()
                })
    return bool(hits), hits


def _format_register_warning(hits: list) -> str:
    if not hits:
        return ""
    lines = ["du-Form Instanzen gefunden (automatischer Regex-Scan — KEINE Bewertung)"]
    lines.append(
        "Die folgenden Treffer sind ROHE REGEX-MATCHES und muessen einzeln im Kontext "
        "geprueft werden. Moegliche Erklaerungen NEBEN einem Registerwechsel: "
        "(a) an das Kind gerichtet, (b) indirekte/erzaehlte Rede oder Zitat, "
        "(c) einzelner Ausrutscher. Nur ein KLARES MUSTER direkter Ansprache an "
        "SPEAKER_01 mit 'du' begruendet I:0."
    )
    for h in hits[:5]:
        lines.append(f"  [{h['timestamp']}] \"{h['text']}\" (match: '{h['match']}')")
    if len(hits) > 5:
        lines.append(f"  ... ({len(hits) - 5} more matches)")
    return "\n".join(lines)


def _format_full_transcript(diarized_transcript: list) -> str:
    """Format transcript as [MM:SS] [SPEAKER_XX] text."""
    lines = []
    for seg in diarized_transcript:
        ts = seg.get("start", 0)
        mm = int(ts) // 60
        ss = int(ts) % 60
        lines.append(f"[{mm:02d}:{ss:02d}] [{seg['speaker']}] {seg['text']}")
    return "\n".join(lines)


_ELEMENT_STATE = re.compile(r"\((i|ii|iii|iv)\)\s*:?\s*\[?\s*(vorhanden|fehlend)", re.IGNORECASE)


def _element_states(justification: str) -> dict[str, str]:
    """Element states from 'Elemente: (i) vorhanden (ii) fehlend …'; the first mention of each counts."""
    states: dict[str, str] = {}
    for element, state in _ELEMENT_STATE.findall(justification or ""):
        states.setdefault(element.lower(), state.lower())
    return states


def _lift_allowed(justification: str, rule: dict) -> bool:
    """True if the checked element was rated 'fehlend' and finding it would satisfy the target level."""
    states = _element_states(justification)
    element = rule["element"]
    if states.get(element) != "fehlend":
        return False
    present = {e for e, s in states.items() if s == "vorhanden"} | {element}
    return set(rule.get("required_elements", [])) <= present and len(present) >= rule.get("min_elements_present", 0)


def _format_video_summary(video_features: dict) -> str:
    if not video_features:
        return "Keine Videodaten verfuegbar."

    lines = []
    d1 = video_features.get("D1_eye_contact", {})
    gaze_rate = d1.get("gaze_on_target", {}).get("rate")
    d1_rel = d1.get("reliability", "unbekannt")
    data_avail = d1.get("data_availability_rate")
    if gaze_rate is not None:
        gaze_pct = round(gaze_rate * 100)
        lines.append(
            f"D1_Blickkontakt: gaze_on_target={gaze_pct}%, "
            f"data_availability={round(data_avail * 100) if data_avail else '?'}%, "
            f"reliability={d1_rel}"
        )

    d2 = video_features.get("D2_positioning", {})
    d2_rel = d2.get("reliability", "unbekannt")
    horizon_valid = d2.get("horizon_valid", False)
    at_rate = d2.get("at_patient_eye_level_rate", {}).get("rate")
    above_rate = d2.get("above_patient_eye_level_rate", {}).get("rate")
    if horizon_valid and at_rate is not None and above_rate is not None:
        at_pct = round(at_rate * 100)
        above_pct = round(above_rate * 100)
        lines.append(
            f"D2_Positionierung: horizon_valid=true, at_eye_level={at_pct}%, "
            f"above={above_pct}%, D2_reliability={d2_rel}"
        )
    else:
        lines.append(
            f"D2_Positionierung: horizon_valid={horizon_valid}, D2_reliability={d2_rel} "
            f"-> nicht auswertbar"
        )

    d3 = video_features.get("D3_posture", {})
    d3_rel = d3.get("reliability", "unbekannt")
    arm_dev = d3.get("baseline_arm_deviation", {}).get("median")
    if arm_dev is not None:
        lines.append(
            f"D3_Haltung: arm_deviation_median={arm_dev:.2f}, reliability={d3_rel}"
        )

    overall_rel = video_features.get(
        "I_professional_behaviour_demeanour", {}
    ).get("overall_reliability", "unbekannt")
    lines.append(f"Gesamtreliability: {overall_rel}")

    return "\n".join(lines)


def _format_interaction_metrics(verbal_features: dict) -> str:
    if not verbal_features:
        return "Keine Interaktionsmetriken verfuegbar."

    summary = verbal_features.get("summary", {})
    speakers = summary.get("speakers", {})
    lines = []

    s00 = speakers.get("SPEAKER_00", {})
    s01 = speakers.get("SPEAKER_01", {})

    ratio_00 = s00.get("speaking_ratio", 0)
    ratio_01 = s01.get("speaking_ratio", 0)
    lines.append(f"Sprechangteil SPEAKER_00: {ratio_00:.1%}")
    lines.append(f"Sprechangteil SPEAKER_01: {ratio_01:.1%}")
    lines.append(f"Turns SPEAKER_00: {s00.get('turn_count', '?')}")
    lines.append(f"Turns SPEAKER_01: {s01.get('turn_count', '?')}")
    lines.append(
        f"Avg Turndauer SPEAKER_00: {s00.get('avg_turn_duration_s', '?'):.1f}s"
        if isinstance(s00.get('avg_turn_duration_s'), float) else
        f"Avg Turndauer SPEAKER_00: ?"
    )
    lines.append(f"Gespraechsdauer gesamt: {summary.get('total_duration_s', '?'):.0f}s")
    lines.append(f"Bedeutungsvolle Pausen: {summary.get('meaningful_pauses', '?')}")
    lines.append(f"Unterbrechungen: {summary.get('interruptions', '?')}")

    return "\n".join(lines)


# ── main class ─────────────────────────────────────────────────────────────────

class InstrumentScorer:
    """
    Generic multi-pass scoring engine.

    One instance per instrument:
        scorer = InstrumentScorer("instruments/LUCAS.json", backend, cfg)
        result = scorer.score(context)
    """

    def __init__(
        self,
        instrument_path: str | Path,
        backend,
        cfg: dict,
        logger: logging.Logger = None,
    ):
        self.backend = backend
        self.cfg = cfg
        self.logger = logger or logging.getLogger(__name__)
        self.instrument = self._load_instrument(Path(instrument_path))
        self._jinja_env = Environment(
            loader=FileSystemLoader(str(_TEMPLATES_DIR)),
            autoescape=False,
            keep_trailing_newline=True,
            undefined=StrictUndefined,
        )
        # Per-call telemetry captured by _generate_with_telemetry and surfaced
        # via result["pass_telemetry"] for Block 3 (runtime + tokens).
        self._telemetry: list[dict] = []

    # ── telemetry helper ──────────────────────────────────────────────────────

    def _generate_with_telemetry(self, prompt: str, pass_cfg: dict,
                                 pass_id: str, attempt: int | None = None) -> str:
        """Call ``self.backend.generate`` and record timing + token usage.

        Appends to ``self._telemetry`` and returns the backend's raw response
        text (so call sites can replace ``self.backend.generate(...)`` with
        ``self._generate_with_telemetry(...)`` without further changes).
        """
        instr_id = (self.instrument or {}).get("id", "instrument")
        t0 = time.monotonic()
        raw = self.backend.generate(prompt, pass_cfg)
        elapsed_s = time.monotonic() - t0
        usage = dict(getattr(self.backend, "last_usage", None) or {})
        # Tokens used by the model's internal reasoning trace.
        # Two-stage detection via _extract_reasoning_prefix: first look for
        # a close tag (</think>, [/THINK], etc.) — this catches Qwen3 thinking-
        # mode; if no tag is present, fall back to "tokens before the last
        # balanced JSON span", which catches Magistral whose chat template
        # strips the boundary tag from the visible response. Non-reasoning
        # models that emit JSON immediately produce an empty prefix → 0 tokens.
        n_reasoning: int | None = 0
        if isinstance(raw, str) and raw:
            try:
                prefix = _extract_reasoning_prefix(raw)
                if prefix:
                    n_reasoning = self.backend.count_tokens(prefix)
            except Exception:
                n_reasoning = None
        self._telemetry.append({
            "instrument": instr_id,
            "pass": pass_id,
            "attempt": attempt,
            "elapsed_s": round(float(elapsed_s), 4),
            "prompt_tokens": usage.get("prompt_tokens"),
            "generated_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": n_reasoning,
        })
        return raw

    # ── public ────────────────────────────────────────────────────────────────

    def score(self, context: dict) -> dict:
        """
        Run all passes and return standardized ScoringResult dict.

        context keys used:
            diarized_transcript, verbal_features, video_nvb,
            spikes_annotation (optional)
        """
        instr = self.instrument
        diarized = context.get("diarized_transcript", [])
        video_features = context.get("video_nvb") or {}
        verbal_features = context.get("verbal_features") or {}

        # Pre-compute helpers (used across passes)
        register_break, register_hits = _detect_register_break(diarized)
        precomputed = {
            "transcript_text": _format_full_transcript(diarized),
            "video_summary": _format_video_summary(video_features),
            "interaction_metrics": _format_interaction_metrics(verbal_features),
            "register_warning": _format_register_warning(register_hits),
            "register_break": register_break,
        }

        # Build item_def lookup
        item_defs: dict[str, dict] = {
            item["id"]: item for item in instr.get("items", [])
        }

        all_items: list[dict] = []
        accepted_ids: set[str] = set()
        overall_note = ""
        # Passes that did not yield all of their items even after retries.
        # Surfaced on the result so the caller (and pipeline_meta) can tell a
        # partial run from a clean one instead of silently dropping items.
        incomplete_passes: list[dict] = []

        for pass_def in instr.get("passes", []):
            pass_type = pass_def.get("type", "standard")

            try:
                if pass_type == "aggregation":
                    overall_note = self._run_aggregation_pass(
                        pass_def, all_items
                    )

                elif pass_type == "sequence_check":
                    seq_result = self._run_sequence_check_pass(
                        pass_def, all_items, precomputed
                    )
                    # Inject sequence fields into the result
                    all_items.append({"_sequence_check": seq_result})

                else:
                    # Standard scoring pass
                    pass_items = [
                        item_defs[iid]
                        for iid in pass_def.get("item_ids", [])
                        if iid in item_defs
                    ]
                    if not pass_items:
                        self.logger.warning(
                            f"Pass {pass_def['id']}: no matching item_defs found"
                        )
                        continue

                    pass_context = self._prepare_context(
                        context, pass_def, precomputed
                    )
                    prompt = self._render_prompt(
                        pass_def["template"], pass_context, pass_items, instr
                    )

                    pass_cfg = {
                        **self.cfg,
                        "max_tokens": pass_def.get("max_tokens", 4000),
                    }

                    self.logger.info(
                        f"Instrument {instr['id']} — running {pass_def['id']} "
                        f"({len(pass_items)} items)"
                    )

                    expected_ids = {
                        iid for iid in pass_def.get("item_ids", [])
                    }
                    max_attempts = 2
                    parsed_items = None

                    for attempt in range(1, max_attempts + 1):
                        raw = self._generate_with_telemetry(prompt, pass_cfg, pass_def["id"], attempt)
                        parsed_items = self._parse_response(raw)
                        if self._telemetry:
                            self._telemetry[-1]["parse_ok"] = parsed_items is not None

                        if parsed_items is None:
                            self.logger.warning(
                                f"Pass {pass_def['id']} attempt {attempt}/{max_attempts}: "
                                f"parse failed completely"
                            )
                            if attempt < max_attempts:
                                self.logger.info(
                                    f"Retrying {pass_def['id']}…"
                                )
                                continue
                            # Final attempt failed — save debug and skip
                            self.logger.error(
                                f"Pass {pass_def['id']}: parse failed after "
                                f"{max_attempts} attempts, skipping"
                            )
                            self._save_raw_debug(
                                instr["id"], pass_def["id"], raw
                            )
                            incomplete_passes.append({
                                "pass_id": pass_def["id"],
                                "item_ids": sorted(expected_ids),
                                "reason": "parse_failed",
                            })
                            break

                        # Check if all expected items were recovered
                        recovered_ids = {
                            (it.get("id") or it.get("item"))
                            for it in parsed_items
                        }
                        missing = expected_ids - recovered_ids
                        if missing and attempt < max_attempts:
                            self.logger.warning(
                                f"Pass {pass_def['id']} attempt {attempt}/{max_attempts}: "
                                f"partial recovery, missing {missing} — retrying"
                            )
                            continue

                        if missing:
                            self.logger.warning(
                                f"Pass {pass_def['id']}: still missing {missing} "
                                f"after {max_attempts} attempts, using partial result"
                            )
                            self._save_raw_debug(
                                instr["id"], pass_def["id"], raw
                            )
                            incomplete_passes.append({
                                "pass_id": pass_def["id"],
                                "item_ids": sorted(missing),
                                "reason": "partial",
                            })
                        break

                    if parsed_items is None:
                        continue

                    for item in parsed_items:
                        item_id = item.get("id") or item.get("item")
                        if not item_id:
                            continue
                        # An item answered in a foreign pass or twice would be summed twice.
                        if item_id not in expected_ids or item_id in accepted_ids:
                            self.logger.warning(
                                f"Pass {pass_def['id']}: ignored item {item_id} "
                                f"(not part of this pass, or already scored)"
                            )
                            continue
                        accepted_ids.add(item_id)
                        rating = item.get("rating")
                        if isinstance(rating, str) and rating.strip().isdigit():
                            item["rating"] = int(rating)   # some answer formats quote the rating
                        item_def = item_defs.get(item_id, {})
                        validated = self._validate_item(
                            item, context, item_def
                        )
                        all_items.append(validated)

            except Exception as e:
                self.logger.error(
                    f"Pass {pass_def.get('id', '?')} failed: {e}", exc_info=True
                )

        return self._compute_result(
            all_items, instr, overall_note, incomplete_passes
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _save_raw_debug(self, instr_id: str, pass_id: str, raw: str) -> None:
        """Dump a raw LLM response that could not be parsed, for debugging."""
        try:
            debug_path = (
                _ROOT / "data" / "debug" / f"{instr_id}_{pass_id}_raw.txt"
            )
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            debug_path.write_text(raw or "", encoding="utf-8")
            self.logger.info(f"Raw output saved to {debug_path}")
        except Exception:
            pass

    def _load_instrument(self, path: Path) -> dict:
        if not path.is_absolute():
            path = _ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Instrument file not found: {path}")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _prepare_context(
        self,
        context: dict,
        pass_def: dict,
        precomputed: dict,
    ) -> dict:
        """Build template variables from context_requirements."""
        req = pass_def.get("context_requirements", {})
        tc = {}

        # Transcript
        transcript_mode = req.get("transcript", "full")
        if transcript_mode == "video_only":
            tc["transcript_text"] = None
        elif transcript_mode == "opening":
            # Send only the first N seconds of transcript for opening-focused passes.
            # This prevents the LLM from skipping opening segments in long transcripts.
            max_seconds = req.get("opening_max_seconds", 120)
            diarized = context.get("diarized_transcript", [])
            opening_segs = [s for s in diarized if s.get("start", 0) <= max_seconds]
            tc["transcript_text"] = _format_full_transcript(opening_segs)
        else:
            tc["transcript_text"] = precomputed["transcript_text"]

        # Optional feature blocks
        if req.get("video_features"):
            tc["video_summary"] = precomputed["video_summary"]
        if req.get("verbal_features"):
            tc["interaction_metrics"] = precomputed["interaction_metrics"]
        if req.get("register_warning"):
            tc["register_warning"] = precomputed["register_warning"]
        if req.get("spikes_annotation"):
            spikes = context.get("spikes_annotation", "")
            if isinstance(spikes, dict):
                spikes = json.dumps(spikes, indent=2, ensure_ascii=False)
            tc["spikes_annotation"] = spikes
        if req.get("emotion_scan"):
            tc["emotion_scan"] = True
        if req.get("phase_focus"):
            tc["phase_focus"] = req["phase_focus"]

        # Video summary always available for video_only passes
        tc.setdefault("video_summary", precomputed["video_summary"])

        # Scenario metadata — always available for templates
        tc["scenario_context"] = context.get("scenario_context", {})
        tc["scenario_display_name"] = context.get("scenario_display_name", "")

        return tc

    def _render_prompt(
        self,
        template_name: str,
        pass_context: dict,
        pass_items: list[dict],
        instrument: dict,
    ) -> str:
        try:
            template = self._jinja_env.get_template(template_name)
        except Exception as e:
            raise RuntimeError(
                f"Template '{template_name}' not found in {_TEMPLATES_DIR}: {e}"
            )
        return template.render(
            items=pass_items,
            scoring_preamble=instrument.get("scoring_preamble", ""),
            **pass_context,
        )

    def _merge_multiple_json_objects(self, text: str) -> str:
        """
        Handle LLM output containing multiple JSON root objects (e.g. {...}\\n{...}).

        When the model outputs two or more separate JSON objects each with an
        "items" array, merge them into a single object.  Returns the merged
        JSON string, or the original text if merging is not applicable.
        """
        # Quick check: are there multiple top-level { } blocks?
        stripped = text.strip()
        if not stripped.startswith("{"):
            return text

        # Try to split on }...{ boundaries at the top level
        objects: list[dict] = []
        i = 0
        n = len(stripped)
        while i < n:
            if stripped[i] != "{":
                i += 1
                continue
            # Walk to find the matching close brace (string-aware)
            depth = 0
            j = i
            in_str = False
            esc = False
            while j < n:
                ch = stripped[j]
                if esc:
                    esc = False
                    j += 1
                    continue
                if ch == '\\' and in_str:
                    esc = True
                    j += 1
                    continue
                if ch == '"':
                    in_str = not in_str
                    j += 1
                    continue
                if in_str:
                    j += 1
                    continue
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth != 0:
                break
            candidate = stripped[i:j + 1]
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    objects.append(obj)
            except json.JSONDecodeError:
                break
            i = j + 1

        if len(objects) <= 1:
            return text  # Single object or couldn't split — no merging needed

        # Merge items arrays from all objects
        merged_items = []
        seen_ids: set = set()
        extra_keys: dict = {}
        for obj in objects:
            for item in obj.get("items", []):
                item_id = item.get("id")
                if item_id and item_id not in seen_ids:
                    merged_items.append(item)
                    seen_ids.add(item_id)
            # Preserve non-items keys from first object
            for k, v in obj.items():
                if k != "items" and k not in extra_keys:
                    extra_keys[k] = v

        merged = {**extra_keys, "items": merged_items}
        self.logger.warning(
            f"Merged {len(objects)} JSON objects into one "
            f"({len(merged_items)} unique items)"
        )
        return json.dumps(merged, ensure_ascii=False)

    @staticmethod
    def _sanitize_json_strings(text: str) -> str:
        """
        Walk JSON text respecting string boundaries and escape any
        unescaped double-quotes found INSIDE string values.

        A ``"`` inside a string is only treated as the **closing** quote if
        the token sequence after it is consistent with valid JSON structure.
        Simple one-char lookahead (``"`` followed by ``,``) is insufficient
        because natural text often contains patterns like ``"Ja", und``
        where the comma is part of the embedded text, not a JSON delimiter.

        Closing-quote rules (checked in order):
        1. ``"`` + ``:``  → closing (value before a key)
        2. ``"`` + ``}``  → closing (last value in object)
        3. ``"`` + ``]``  → closing (last element in array)
        4. ``"`` + EOF    → closing
        5. ``"`` + ``,``  → closing ONLY if the token after the comma is
           ``"``  ``{``  ``[``  or a digit/minus (i.e. valid JSON value
           start).  Otherwise it's an embedded quote.
        """
        out: list[str] = []
        in_string = False
        i = 0
        n = len(text)

        while i < n:
            ch = text[i]

            # Handle escape sequences inside strings
            if in_string and ch == '\\':
                # Pass through the backslash and the next char unchanged
                out.append(ch)
                if i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                else:
                    i += 1
                continue

            if ch == '"':
                if not in_string:
                    # Entering a string
                    in_string = True
                    out.append(ch)
                else:
                    # Inside a string — is this the closing quote?
                    # Look ahead past whitespace for a structural char
                    j = i + 1
                    while j < n and text[j] in ' \t\r\n':
                        j += 1
                    next_ch = text[j] if j < n else ''
                    if next_ch in (':', '}', ']', ''):
                        # Definitely a closing quote
                        in_string = False
                        out.append(ch)
                    elif next_ch == ',':
                        # Ambiguous: could be JSON delimiter or embedded
                        # text like "Ja", und...
                        # Check what comes AFTER the comma
                        k = j + 1
                        while k < n and text[k] in ' \t\r\n':
                            k += 1
                        after_comma = text[k] if k < n else ''
                        if after_comma in ('"', '{', '[', '-') or after_comma.isdigit():
                            # Looks like a valid JSON value start → real closer
                            in_string = False
                            out.append(ch)
                        else:
                            # Embedded quote (e.g. "Ja", und weiter)
                            out.append('\\"')
                    else:
                        # Embedded quote — escape it
                        out.append('\\"')
            else:
                out.append(ch)

            i += 1

        return ''.join(out)

    def _parse_response(self, raw: str) -> list[dict] | None:
        """Parse LLM JSON response; returns items list or None on failure."""
        # Reasoning models prepend a long <think>…</think> / [THINK]…[/THINK]
        # trace; its prose (brackets, quotes, pseudo-JSON drafts, [MM:SS]
        # tokens) desyncs the balanced-span / string-aware extractors below,
        # so drop everything up to and including the close tag first.
        text = _strip_reasoning_block(raw.strip())
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        # Remove invalid JSON escape sequences: \' → ' (single quotes never need escaping in JSON)
        text = text.replace("\\'", "'")

        # Handle multiple JSON root objects: model sometimes outputs {…}\n{…}
        # Merge their "items" arrays into a single object.
        text = self._merge_multiple_json_objects(text)

        parsed = None

        # Try direct parse
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try brace extract
        # Try the LAST balanced top-level JSON span first.  Thinking-model
        # outputs often contain example JSON inside a <think> block before
        # the actual final answer; the last balanced {…} is what matters.
        if parsed is None:
            for candidate in reversed(_iter_top_level_json(text)):
                try:
                    parsed = json.loads(candidate)
                    break
                except json.JSONDecodeError:
                    continue

        # Legacy brace extract — fallback when iter_top_level_json misses.
        if parsed is None:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                candidate = text[start:end + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    pass

        # Use json-repair library — handles unescaped quotes, truncation,
        # and other LLM JSON malformations generically.
        if parsed is None:
            try:
                repaired_str = repair_json(text, return_objects=False)
                parsed = json.loads(repaired_str)
                self.logger.warning("JSON recovered by json-repair")
            except Exception:
                pass

        if parsed is None:
            # Diagnostic: find exact failure position
            try:
                json.loads(text[text.find("{"):text.rfind("}") + 1] if "{" in text else text)
            except json.JSONDecodeError as _je:
                _pos = _je.pos
                _snippet = text[max(0, _pos - 80): _pos + 80]
                self.logger.error(
                    f"JSON parse failed at char {_pos}: {_snippet!r}"
                )
            self.logger.error(
                f"JSON parse failed. Raw (first 600): {raw[:600]!r}"
            )
            # Last resort: extract any fully-completed item objects from truncated output
            partial = _extract_partial_items(text)
            if partial:
                self.logger.warning(
                    f"Partial recovery: salvaged {len(partial)} item(s) from malformed response"
                )
                return partial
            # Final attempt: close truncated text then extract partial items
            closed = _close_truncated_json(text)
            if closed != text:
                partial_closed = _extract_partial_items(closed)
                if partial_closed:
                    self.logger.warning(
                        f"Partial recovery (after closing): "
                        f"salvaged {len(partial_closed)} item(s)"
                    )
                    return partial_closed
            return None

        # Extract items list. Filter to dicts only — json-repair sometimes
        # returns mixed shapes (ints, list-of-list) when recovering truncated
        # output, and the caller expects list[dict].
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict) and "items" in parsed:
            items = parsed["items"]
        else:
            return None
        flat: list[dict] = []
        for el in items:
            if isinstance(el, dict):
                flat.append(el)
            elif isinstance(el, list):
                flat.extend(x for x in el if isinstance(x, dict))
        return flat or None

    def _validate_item(
        self,
        item: dict,
        context: dict,
        item_def: dict,
    ) -> dict:
        """Apply validation_rules from item_def."""
        flags = item.setdefault("validation_flags", [])
        rating = item.get("rating")
        video_features = context.get("video_nvb") or {}

        for rule in item_def.get("validation_rules", []):
            rule_type = rule.get("type")

            if rule_type == "video_threshold":
                field_path = rule.get("field", "").split(".")
                value = video_features
                for key in field_path:
                    if isinstance(value, dict):
                        value = value.get(key)
                    else:
                        value = None
                        break
                if value is None:
                    continue
                if rule.get("as_shown_percent"):
                    # The prompt shows round(value * 100) %; compare that, not the raw rate.
                    value = round(value * 100) / 100
                op = rule.get("operator", "<")
                threshold = rule.get("threshold", 0.75)
                blocked_score = rule.get("blocked_score")
                forced_score = rule.get("forced_score")

                triggered = (
                    (op == "<" and value < threshold) or
                    (op == "<=" and value <= threshold) or
                    (op == ">" and value > threshold) or
                    (op == ">=" and value >= threshold)
                )
                if triggered and rating == blocked_score:
                    msg = rule.get("message", f"video_threshold violated")
                    msg = msg.replace("{value}", f"{value:.2f}")
                    flags.append(msg)
                    item["rating"] = forced_score
                    item["justification"] = (
                        item.get("justification", "") +
                        f" [VALIDATOR: {msg}]"
                    )
                    self.logger.warning(
                        f"Item {item.get('id', '?')}: {msg}"
                    )

            elif rule_type == "reliability_gate":
                field_path = rule.get("field", "").split(".")
                value = video_features
                for key in field_path:
                    if isinstance(value, dict):
                        value = value.get(key)
                    else:
                        value = None
                        break
                blocked_score = rule.get("blocked_score")
                forced_score = rule.get("forced_score")
                gate_value = rule.get("value", "low")
                if value == gate_value and rating == blocked_score:
                    msg = rule.get("message", f"reliability_gate: {value}")
                    flags.append(msg)
                    item["rating"] = forced_score
                    item["justification"] = (
                        item.get("justification", "") +
                        f" [VALIDATOR: {msg}]"
                    )
                    self.logger.warning(
                        f"Item {item.get('id', '?')}: {msg}"
                    )

            elif rule_type == "disallow_score":
                disallowed = rule.get("disallowed")
                forced_score = rule.get("forced_score", 0)
                if rating == disallowed:
                    msg = rule.get(
                        "message",
                        f"disallowed score {disallowed} → forced to {forced_score}"
                    )
                    flags.append(msg)
                    item["rating"] = forced_score
                    item["justification"] = (
                        item.get("justification", "") +
                        f" [VALIDATOR: {msg}]"
                    )
                    self.logger.warning(
                        f"Item {item.get('id', '?')}: {msg}"
                    )

            elif rule_type == "transcript_keyword_floor":
                blocked_score = rule.get("blocked_score")
                forced_score = rule.get("forced_score")
                justification_pattern = rule.get(
                    "justification_pattern", "(iv) fehlend"
                )
                if (
                    rating == blocked_score
                    and justification_pattern
                    in item.get("justification", "")
                ):
                    speaker = rule.get("speaker", "SPEAKER_00")
                    max_seconds = rule.get("max_seconds", 120)
                    keywords = rule.get("keywords", [])
                    diarized = context.get("diarized_transcript", [])
                    opening_segs = [
                        s for s in diarized
                        if s.get("start", 0) <= max_seconds
                        and s.get("speaker") == speaker
                    ]
                    matched_kw = None
                    matched_ts = None
                    for seg in opening_segs:
                        text_lower = seg.get("text", "").lower()
                        for kw in keywords:
                            if kw.lower() in text_lower:
                                matched_kw = kw
                                ts = seg.get("start", 0)
                                mm = int(ts) // 60
                                ss = int(ts) % 60
                                matched_ts = f"{mm:02d}:{ss:02d}"
                                break
                        if matched_kw:
                            break
                    if matched_kw:
                        msg = rule.get("message", "").replace(
                            "{keyword}", matched_kw
                        ).replace("{timestamp}", matched_ts or "?")
                        flags.append(msg)
                        item["rating"] = forced_score
                        item["justification"] = (
                            item.get("justification", "") +
                            f" [VALIDATOR: {msg}]"
                        )
                        self.logger.warning(
                            f"Item {item.get('id', '?')}: {msg}"
                        )

            elif rule_type == "llm_medical_reason_check":
                blocked_score = rule.get("blocked_score")
                forced_score = rule.get("forced_score")
                if rating == blocked_score and _lift_allowed(item.get("justification", ""), rule):
                    speaker = rule.get("speaker", "SPEAKER_00")
                    max_seconds = rule.get("max_seconds", 120)
                    diarized = context.get("diarized_transcript", [])
                    opening_segs = [
                        s for s in diarized
                        if s.get("start", 0) <= max_seconds
                        and s.get("speaker") == speaker
                    ]
                    if not opening_segs:
                        continue

                    # Format opening segments for LLM
                    seg_lines = []
                    for s in opening_segs:
                        ts = s.get("start", 0)
                        mm = int(ts) // 60
                        ss_val = int(ts) % 60
                        seg_lines.append(
                            f"[{mm:02d}:{ss_val:02d}] {s.get('text', '')}"
                        )
                    transcript_excerpt = "\n".join(seg_lines)

                    check_prompt = (
                        rule.get("prompt", "")
                        + "\n\nTranskript:\n"
                        + transcript_excerpt
                    )

                    try:
                        check_cfg = {
                            **self.cfg,
                            "max_tokens": 200,
                        }
                        raw_resp = self._generate_with_telemetry(
                            check_prompt, check_cfg, "validator_check"
                        )
                        if self._telemetry:
                            self._telemetry[-1]["parse_ok"] = False
                        # Parse JSON response
                        resp_text = raw_resp.strip()
                        resp_text = re.sub(
                            r"^```(?:json)?\s*", "", resp_text,
                            flags=re.MULTILINE
                        )
                        resp_text = re.sub(
                            r"\s*```$", "", resp_text,
                            flags=re.MULTILINE
                        )
                        start_idx = resp_text.find("{")
                        end_idx = resp_text.rfind("}")
                        if start_idx != -1 and end_idx > start_idx:
                            resp_text = resp_text[start_idx:end_idx + 1]
                        check_result = json.loads(resp_text)
                        if self._telemetry:
                            self._telemetry[-1]["parse_ok"] = True

                        if check_result.get("medical_reason_found"):
                            kw = check_result.get("keyword", "?")
                            ts_str = check_result.get("timestamp", "?")
                            msg = rule.get("message", "").replace(
                                "{keyword}", str(kw)
                            ).replace("{timestamp}", str(ts_str))
                            flags.append(msg)
                            item["rating"] = forced_score
                            item["justification"] = (
                                item.get("justification", "")
                                + f" [VALIDATOR: {msg}]"
                            )
                            self.logger.warning(
                                f"Item {item.get('id', '?')}: {msg}"
                            )
                    except (json.JSONDecodeError, Exception) as exc:
                        self.logger.warning(
                            f"llm_medical_reason_check failed for "
                            f"item {item.get('id', '?')}: {exc} — skipping"
                        )

        return item

    def _run_aggregation_pass(
        self,
        pass_def: dict,
        all_items: list[dict],
    ) -> str:
        """Run aggregation pass (LUCAS pass 7): overall summary."""
        scorable = [
            i for i in all_items if not i.get("_sequence_check")
        ]
        total = sum(
            i.get("rating", 0) for i in scorable
            if isinstance(i.get("rating"), (int, float))
        )
        items_json = json.dumps(scorable, ensure_ascii=False, indent=2)

        try:
            template = self._jinja_env.get_template(pass_def["template"])
        except Exception as e:
            self.logger.error(f"Aggregation template load failed: {e}")
            return ""

        prompt = template.render(
            items_json=items_json,
            total_score=total,
            scoring_preamble=self.instrument.get("scoring_preamble", ""),
        )
        pass_cfg = {**self.cfg, "max_tokens": pass_def.get("max_tokens", 2000)}
        raw = self._generate_with_telemetry(prompt, pass_cfg, pass_def.get("id", "aggregation"))

        # Reasoning models (Magistral, Qwen3, …) wrap the answer in a
        # <think> block — sometimes with example JSON inside it — so a naive
        # fence-strip + json.loads silently fails and the summary comes back
        # empty.  Use the same robust extractor as the item passes.
        parsed = _parse_json_object(raw)
        if self._telemetry:
            self._telemetry[-1]["parse_ok"] = parsed is not None
        parsed = parsed or {}
        summary = str(parsed.get("overall_summary", "") or "").strip()
        if not summary:
            self.logger.warning(
                f"Aggregation pass {pass_def.get('id', '?')}: no usable "
                f"overall_summary in LLM response — leaving it blank"
            )
            self._save_raw_debug(
                self.instrument.get("id", "instrument"),
                pass_def.get("id", "aggregation"),
                raw,
            )
        return summary

    def _run_sequence_check_pass(
        self,
        pass_def: dict,
        all_items: list[dict],
        precomputed: dict,
    ) -> dict:
        """Run sequence check pass (SPIKES pass 7)."""
        scorable = [
            i for i in all_items if not i.get("_sequence_check")
        ]
        items_json = json.dumps(scorable, ensure_ascii=False, indent=2)

        try:
            template = self._jinja_env.get_template(pass_def["template"])
        except Exception as e:
            self.logger.error(f"Sequence check template load failed: {e}")
            return {"sequence_correct": None, "sequence_note": "template error"}

        prompt = template.render(
            items_json=items_json,
            scoring_preamble=self.instrument.get("scoring_preamble", ""),
        )
        pass_cfg = {**self.cfg, "max_tokens": pass_def.get("max_tokens", 2000)}
        raw = self._generate_with_telemetry(prompt, pass_cfg, pass_def.get("id", "sequence_check"))

        parsed = _parse_json_object(raw)
        if self._telemetry:
            self._telemetry[-1]["parse_ok"] = (
                isinstance(parsed, dict) and "sequence_correct" in parsed
            )
        if isinstance(parsed, dict) and "sequence_correct" in parsed:
            return parsed
        self.logger.warning(
            f"Sequence-check pass {pass_def.get('id', '?')}: unparseable "
            f"response — recording sequence_correct=None"
        )
        self._save_raw_debug(
            self.instrument.get("id", "instrument"),
            pass_def.get("id", "sequence_check"),
            raw,
        )
        return {"sequence_correct": None, "sequence_note": "parse error"}

    def _compute_result(
        self,
        all_items: list[dict],
        instrument: dict,
        overall_note: str,
        incomplete_passes: list[dict] | None = None,
    ) -> dict:
        """Build standardized ScoringResult dict."""
        # Extract sequence check if present
        sequence_check = None
        scored_items = []
        for item in all_items:
            if item.get("_sequence_check"):
                sequence_check = item["_sequence_check"]
            else:
                scored_items.append(item)

        # Build item_def lookup for max_score and metadata
        item_defs: dict[str, dict] = {
            d["id"]: d for d in instrument.get("items", [])
        }

        result_items = []
        raw_score = 0
        max_possible = 0
        by_category: dict[str, dict] = {}
        critical_misses = []
        critical_false_positives = []
        invalid_rating_ids = []

        for item in scored_items:
            item_id = item.get("id") or item.get("item")
            if not item_id:
                continue

            idef = item_defs.get(item_id, {})
            scale = idef.get("scale", [0, 1, 2])
            numeric_scale = [v for v in scale if isinstance(v, (int, float))]
            item_max = int(max(numeric_scale)) if numeric_scale else 2

            rating = item.get("rating")
            rating_numeric = None
            if isinstance(rating, (int, float)):
                rating_numeric = int(rating)
            elif rating == "NA":
                rating_numeric = None
            if rating == "NA" and idef.get("type") != "conditional":
                # NA is allowed only where the situation may not occur; here it means not done.
                rating, rating_numeric = 0, 0
                item.setdefault("validation_flags", []).append("NA on a non-conditional item — counted as 0")
                self.logger.warning(f"Item {item_id}: NA on a non-conditional item — counted as 0")
            elif rating_numeric is None and rating != "NA":
                # Left out of the sum, as before, but no longer silently.
                msg = f"invalid rating {rating!r} — not counted"
                item.setdefault("validation_flags", []).append(msg)
                invalid_rating_ids.append(item_id)
                self.logger.warning(f"Item {item_id}: {msg}")

            # Scale labels
            scale_labels = idef.get("scale_labels", {})
            if rating_numeric is not None:
                rating_label = scale_labels.get(
                    str(rating_numeric),
                    scale_labels.get(rating_numeric, "")
                )
            else:
                rating_label = "NA"

            category = idef.get("category", item.get("category", ""))
            critical = idef.get("critical", False)

            # Accumulate scores (skip NA items)
            if rating_numeric is not None:
                raw_score += rating_numeric
                max_possible += item_max

                if category:
                    if category not in by_category:
                        by_category[category] = {"raw": 0, "max": 0}
                    by_category[category]["raw"] += rating_numeric
                    by_category[category]["max"] += item_max

            # Critical item checks
            if critical and rating_numeric == 0:
                critical_misses.append({
                    "id": item_id,
                    "name": idef.get("name", item.get("name", "")),
                    "category": category,
                    "justification": item.get("justification", ""),
                })
            if critical and rating_numeric == item_max and item_max > 0:
                # Not a false positive — just noting full score on critical
                pass

            result_items.append({
                "id": item_id,
                "name": idef.get("name", item.get("name", "")),
                "category": category,
                "critical": critical,
                "rating": rating if rating == "NA" else rating_numeric,
                "max_score": item_max if rating != "NA" else None,
                "rating_label": rating_label,
                "justification": item.get("justification", ""),
                "evidence": item.get("evidence", []),
                "validation_flags": item.get("validation_flags", []),
            })

        # Compute by_category percentages
        for cat_data in by_category.values():
            cat_data["pct"] = (
                round(cat_data["raw"] / cat_data["max"] * 100, 1)
                if cat_data["max"] > 0 else 0.0
            )

        normalised = (
            round(raw_score / max_possible * 100, 1)
            if max_possible > 0 else 0.0
        )

        result = {
            "instrument_id": instrument.get("id", ""),
            "instrument_name": instrument.get("name", ""),
            "domain": instrument.get("domain", ""),
            "items": result_items,
            "summary": {
                "raw_score": raw_score,
                "max_possible_score": max_possible,
                "normalised_score_pct": normalised,
                "by_category": by_category,
            },
            "critical_misses": critical_misses,
            "overall_note": overall_note,
        }
        if invalid_rating_ids:
            result["invalid_rating_ids"] = invalid_rating_ids

        # Inject sequence_check fields if present (SPIKES)
        if sequence_check:
            result["sequence_correct"] = sequence_check.get("sequence_correct")
            result["sequence_note"] = sequence_check.get("sequence_note", "")

        # Flag partial scoring so downstream can tell it apart from a clean run
        if incomplete_passes:
            present = {it["id"] for it in result_items}
            missing_ids = sorted({
                iid
                for p in incomplete_passes
                for iid in p.get("item_ids", [])
                if iid not in present
            })
            result["incomplete_passes"] = incomplete_passes
            if missing_ids:
                result["missing_item_ids"] = missing_ids

        # Per-LLM-call telemetry captured during this scorer's score() run.
        # Aggregated downstream by analysis/cross_model_runtime.py for Block 3
        # (wall-clock per pass, prompt / generated / reasoning token counts).
        if self._telemetry:
            result["pass_telemetry"] = list(self._telemetry)

        return result
