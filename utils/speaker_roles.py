"""Make the clinician SPEAKER_00 right after diarization.

whisper-diarization labels speakers in order of appearance, but every later stage
assumes SPEAKER_00 is the clinician; if needed, the two labels are swapped here.
"""
from __future__ import annotations

import re

CLINICIAN_LABEL = "SPEAKER_00"
INTRO_WINDOW_S = 180.0
# Without an introduction, the talk-share lead needed for "moderate" confidence.
# Clinicians lead these conversations: 62-85 % talk share in the 16 study
# sessions with correct labels.
MIN_CONFIDENT_TALK_SHARE = 0.60

_DOCTOR = (r"(?:(?:assistenz|stations|ober|fach|kinder)?(?:a|ä|ae)rzt(?:in)?"
           r"|doktor(?:in)?|dr\.)")
_FIRST_PERSON = r"(?:ich bin|mein name(?: ist)?|ich hei(?:ß|ss)e)"
# Text between the two parts: same sentence, and no preposition — so
# "ich bin mit ihm beim Kinderarzt gewesen" is not read as an introduction.
_GAP = r"(?:(?!\b(?:beim|bei|zum|zur|vom|von|mit|zu|nach|wie)\b)[^.?!])"
# A doctor introducing themselves: "ich bin (die) Assistenzärztin",
# "mein Name ist X, Stationsarzt", or "Stationsärztin, mein Name ist X".
# Merely mentioning a doctor ("ich möchte den Oberarzt sprechen") does not count.
_SELF_INTRO = re.compile(
    rf"\b{_FIRST_PERSON}\b{_GAP}{{0,60}}?{_DOCTOR}|{_DOCTOR}{_GAP}{{0,30}}?\bmein name\b",
    re.IGNORECASE,
)


def _speaking_time(transcript: list[dict]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for seg in transcript:
        spk = seg.get("speaker")
        totals[spk] = totals.get(spk, 0.0) + max(0.0, seg["end"] - seg["start"])
    return totals


def _intro_scores(transcript: list[dict], speakers: list[str]) -> dict[str, int]:
    scores = {s: 0 for s in speakers}
    for seg in transcript:
        if seg.get("start", 0.0) > INTRO_WINDOW_S or seg.get("speaker") not in scores:
            continue
        if _SELF_INTRO.search(seg.get("text", "")):
            scores[seg["speaker"]] += 1
    return scores


def assign_clinician_role(transcript: list[dict]) -> tuple[list[dict], dict]:
    """Return (transcript with the clinician as SPEAKER_00, decision record).

    Evidence, strongest first: a clinician self-introduction in the opening
    minutes, then share of speaking time. Disagreement or weak evidence gives
    confidence "uncertain" so the session can be checked by hand. Only the two
    speakers with the most speaking time are considered; any other label
    (e.g. UNKNOWN from an empty diarization block) is left as is.
    """
    speaking = _speaking_time(transcript)
    diarized = [s for s in speaking if s and re.fullmatch(r"SPEAKER_\d+", s)]
    main = sorted(diarized, key=speaking.get, reverse=True)[:2]
    record = {"clinician_original_label": CLINICIAN_LABEL, "relabelled": False,
              "confidence": "not_applicable", "reason": "", "talk_share": {},
              "intro_score": {}}
    if len(main) < 2 or CLINICIAN_LABEL not in main:
        record["reason"] = "fewer than two diarized speakers, or no SPEAKER_00"
        return transcript, record

    total = speaking[main[0]] + speaking[main[1]]
    share = {s: round(speaking[s] / total, 3) for s in main}
    intro = _intro_scores(transcript, main)
    record.update(talk_share=share, intro_score=intro)

    talk_leader = max(main, key=share.get)
    intro_leader = max(main, key=intro.get) if max(intro.values()) > 0 else None
    if intro_leader and intro[main[0]] == intro[main[1]]:
        intro_leader = None   # both introduced themselves equally — no evidence

    if intro_leader and intro_leader == talk_leader:
        clinician, confidence, reason = intro_leader, "high", "self-introduction and talk share agree"
    elif intro_leader:
        clinician, confidence, reason = intro_leader, "uncertain", "self-introduction and talk share disagree"
    elif share[talk_leader] >= MIN_CONFIDENT_TALK_SHARE:
        clinician, confidence, reason = talk_leader, "moderate", "no self-introduction found; talk share only"
    else:
        clinician, confidence, reason = talk_leader, "uncertain", "no self-introduction and no clear talk-share lead"

    record.update(clinician_original_label=clinician, confidence=confidence, reason=reason)
    if clinician == CLINICIAN_LABEL:
        return transcript, record

    swap = {clinician: CLINICIAN_LABEL, CLINICIAN_LABEL: clinician}
    relabelled = [{**seg, "speaker": swap.get(seg.get("speaker"), seg.get("speaker"))}
                  for seg in transcript]
    record["relabelled"] = True
    return relabelled, record
