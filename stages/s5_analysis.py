"""
Stage 5: LLM-Based Analysis & Rating
======================================
Generic instrument loop driven by the ``scenarios`` block in
``session_overview.json`` (project root).

Every scenario defines a list of instruments:
  "Diabetes":      ["LUCAS", "SPIKES", "Diabetes_CC"]
  "LP_Aufklaerung":["LUCAS", "GSLP", "LP_Aufklaerung"]
  "Bauchschmerzen":["LUCAS"]

For each instrument:
  scorer = InstrumentScorer(f"instruments/{inst_id}.json", backend, cfg)
  results[inst_id] = scorer.score(context)

Instruments are scored independently: no instrument requests the SPIKES result
(context_requirements.spikes_annotation), so the order does not feed one
instrument's output into another's prompt. The SPIKES result is stored as
spikes_annotation in analysis.json for the report and the analysis scripts.
"""

import json
from pathlib import Path

from stages import STAGE_OUTPUT_DIRS
from stages.base import BaseStage
from utils.scorers.instrument_scorer import InstrumentScorer
from utils.llm_backends import get_llm_backend, LLMBackend
from utils.artifact_io import save_artifact


_DEFAULT_SCENARIO_CONFIG: dict = {
    "instruments": [],
    "display_name": "Unbekanntes Szenario",
}


def _load_scenario_definitions() -> dict[str, dict]:
    """Load the ``scenarios`` block from ``session_overview.json``.

    This replaces the legacy ``templates/scenario_catalog.json`` — all
    scenario → instrument mappings now live in session_overview.json.
    """
    overview_path = Path(__file__).parent.parent / "session_overview.json"
    if not overview_path.exists():
        return {}
    try:
        with open(overview_path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("scenarios", {})
    except (json.JSONDecodeError, IOError) as e:
        print(f"⚠ Error loading session_overview.json: {e}")
        return {}


class LLMAnalysisStage(BaseStage):
    """Stage 5: Generic instrument loop."""

    def __init__(self, config: dict):
        super().__init__(config)
        self._llm_backend: LLMBackend | None = None

    def _initialize_backend(self, cfg: dict) -> LLMBackend:
        if self._llm_backend is None:
            backend_name = cfg.get("backend", "llama_cpp")
            self._llm_backend = get_llm_backend(
                backend_name, cfg, logger_instance=self.logger
            )
        return self._llm_backend

    def run(self, ctx: dict) -> dict:
        cfg = self._get_stage_config("llm")
        output_dir = Path(ctx["output_base"]) / STAGE_OUTPUT_DIRS["analysis"]
        output_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Resolve scenario ────────────────────────────────────────────

        _metadata = self._resolve_artifact(
            ctx.get("artifacts", {}).get("metadata")
        ) or {}
        scenario_id = _metadata.get("scenario", {}).get("id", "").strip()

        if not scenario_id:
            from utils.scenario_map import resolve_scenario_id

            session_id = ctx.get("session_id", "")
            scenario_id = resolve_scenario_id(session_id)
            if scenario_id:
                self.logger.info(
                    f"scenario_id resolved from mapping file: "
                    f"'{session_id}' → '{scenario_id}'"
                )
            else:
                self.logger.warning(
                    f"Could not resolve scenario_id for session '{session_id}'. "
                    "Running with empty instrument list."
                )
        else:
            from utils.scenario_map import _canonicalise

            canonical = _canonicalise(scenario_id)
            if canonical != scenario_id:
                self.logger.info(
                    f"scenario_id normalised: '{scenario_id}' → '{canonical}'"
                )
                scenario_id = canonical

        scenario_definitions = _load_scenario_definitions()
        scenario_cfg = scenario_definitions.get(scenario_id, _DEFAULT_SCENARIO_CONFIG)
        instruments = scenario_cfg.get("instruments", [])

        self.logger.info(
            f"Scenario: '{scenario_id}' "
            f"({scenario_cfg.get('display_name', 'unknown')}) | "
            f"instruments={instruments}"
        )

        # ── 2. Assemble context ────────────────────────────────────────────

        context = self._build_context(ctx)
        context["scenario_context"] = scenario_cfg.get("scenario_context", {})
        context["scenario_display_name"] = scenario_cfg.get("display_name", "")
        self.logger.info(
            f"Context assembled: "
            f"{len(context['diarized_transcript'])} transcript segments, "
            f"video_nvb={'present' if context.get('video_nvb') else 'absent'}"
        )
        context_path = output_dir / "assembled_context.json"
        save_artifact(
            context, context_path,
            description="assembled_context", logger_instance=self.logger
        )

        backend = self._initialize_backend(cfg)

        # ── 3. Run instruments in order ────────────────────────────────────

        results: dict[str, dict] = {}
        instruments_dir = Path(__file__).parent.parent / "instruments"

        for inst_id in instruments:
            instrument_path = instruments_dir / f"{inst_id}.json"
            if not instrument_path.exists():
                self.logger.error(
                    f"Instrument file not found: {instrument_path} — skipping"
                )
                continue

            self.logger.info(f"Scoring instrument: {inst_id}")
            try:
                scorer = InstrumentScorer(
                    instrument_path=instrument_path,
                    backend=backend,
                    cfg=cfg,
                    logger=self.logger,
                )
                result = scorer.score(context)
                results[inst_id] = result

                # Save per-instrument artifact
                inst_path = output_dir / f"{inst_id.lower()}_result.json"
                save_artifact(
                    result, inst_path,
                    description=f"{inst_id}_result", logger_instance=self.logger
                )

                raw = result.get("summary", {}).get("raw_score", "?")
                max_s = result.get("summary", {}).get("max_possible_score", "?")
                self.logger.info(
                    f"{inst_id} complete: {raw}/{max_s}"
                )

            except Exception as e:
                self.logger.error(f"Instrument {inst_id} failed: {e}", exc_info=True)
                results[inst_id] = {"error": str(e), "instrument_id": inst_id}

        # ── 4. Combine into final analysis artifact ────────────────────────

        analysis = {
            "scenario_id": scenario_id,
            "scenario_name": scenario_cfg.get("display_name", ""),
            "instruments_run": list(results.keys()),
            "results": results,
        }

        # Surface any instrument that did not produce all of its items so the
        # caller can mark the stage non-OK instead of pretending it succeeded.
        incomplete = {}
        for inst_id, res in results.items():
            if not isinstance(res, dict):
                continue
            if res.get("error"):
                incomplete[inst_id] = {"error": res["error"]}
            elif res.get("incomplete_passes"):
                incomplete[inst_id] = {
                    "incomplete_passes": res["incomplete_passes"],
                    "missing_item_ids": res.get("missing_item_ids", []),
                }
        if incomplete:
            analysis["incomplete"] = incomplete
            self.logger.warning(f"Analysis incomplete — {incomplete}")
            ctx.setdefault("stage_warnings", {}).setdefault(
                "analysis", []
            ).append(f"incomplete instrument scoring: {incomplete}")

        # Backward-compatible flattened fields for downstream scripts
        if "LUCAS" in results:
            lucas = results["LUCAS"]
            lucas_items = lucas.get("items", [])
            analysis["lucas_analysis"] = {
                "lucas_items": [
                    {**item, "item": item.get("id")}
                    for item in lucas_items
                ],
                "total_score": lucas.get("summary", {}).get("raw_score", 0),
                "overall_summary": lucas.get("overall_note", ""),
            }
            analysis["lucas_total_score"] = lucas.get("summary", {}).get("raw_score", 0)
            analysis["lucas_max_score"] = lucas.get("summary", {}).get("max_possible_score", 18)

        if "SPIKES" in results:
            spikes = results["SPIKES"]
            analysis["spikes_annotation"] = spikes
            analysis["spikes_was_run"] = True
        else:
            analysis["spikes_was_run"] = False

        # Clinical content (first non-LUCAS, non-SPIKES instrument)
        cc_instruments = [
            k for k in results
            if k not in ("LUCAS", "SPIKES")
        ]
        if cc_instruments:
            # Merge all clinical instruments into a single clinical_content entry
            cc_items = []
            cc_raw = 0
            cc_max = 0
            for cid in cc_instruments:
                cr = results[cid]
                cc_items.extend(cr.get("items", []))
                cc_raw += cr.get("summary", {}).get("raw_score", 0)
                cc_max += cr.get("summary", {}).get("max_possible_score", 0)
            # Order checks (GSLP pass 6) score no items; keep them for the report.
            sequence_checks = {
                cid: {"sequence_correct": results[cid].get("sequence_correct"),
                      "sequence_note": results[cid].get("sequence_note", "")}
                for cid in cc_instruments if "sequence_correct" in results[cid]
            }
            # Per-instrument totals so the report can show each checklist on its own.
            by_instrument = {
                cid: {"name": results[cid].get("instrument_name", cid),
                      "item_ids": [it.get("id") for it in results[cid].get("items", [])],
                      **{k: results[cid].get("summary", {}).get(k)
                         for k in ("raw_score", "max_possible_score", "normalised_score_pct")}}
                for cid in cc_instruments if "items" in results[cid]
            }
            analysis["clinical_content"] = {
                "items": cc_items,
                "sequence_checks": sequence_checks,
                "by_instrument": by_instrument,
                "critical_misses": [m for cid in cc_instruments
                                    for m in results[cid].get("critical_misses", [])],
                "raw_score": cc_raw,
                "max_possible_score": cc_max,
                "normalised_score_pct": (
                    round(cc_raw / cc_max * 100, 1) if cc_max > 0 else 0.0
                ),
            }

        analysis_path = output_dir / "analysis.json"
        save_artifact(
            analysis, analysis_path,
            description="analysis", logger_instance=self.logger
        )

        # Flat per-LLM-call telemetry for Block 3 (runtime + tokens) and
        # Block 4 (parse-failure rate). One JSON object per line; each row
        # already carries instrument / pass / attempt / elapsed_s /
        # prompt_tokens / generated_tokens / reasoning_tokens / parse_ok
        # (the last set by InstrumentScorer at every parse site).
        telemetry_path = output_dir / "pass_telemetry.jsonl"
        session_id = ctx.get("session_id", "")
        n_rows = 0
        with open(telemetry_path, "w", encoding="utf-8") as fh:
            for inst_id, res in results.items():
                if not isinstance(res, dict):
                    continue
                for row in res.get("pass_telemetry", []) or []:
                    rec = {"session_id": session_id, **row}
                    rec.setdefault("instrument", inst_id)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_rows += 1
        self.logger.info(
            f"pass_telemetry: wrote {n_rows} rows → {telemetry_path}"
        )

        ctx["artifacts"].update({
            "assembled_context": context,
            "assembled_context_path": str(context_path),
            "analysis": analysis,
            "analysis_path": str(analysis_path),
            # Backward-compatible keys
            "lucas_analysis": analysis.get("lucas_analysis", {}),
            "spikes_annotation": analysis.get("spikes_annotation", {}),
            "spikes_was_run": analysis.get("spikes_was_run", False),
            "clinical_content": analysis.get("clinical_content", {}),
        })

        return ctx

    def _build_context(self, ctx: dict) -> dict:
        """Assemble context dict from pipeline artifacts."""
        transcript = self._resolve_artifact(ctx["artifacts"]["transcript"])
        features = self._resolve_artifact(ctx["artifacts"]["features"])
        verbal = features["verbal"]

        context: dict = {
            "diarized_transcript": [
                {
                    "speaker": seg["speaker"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                }
                for seg in transcript
            ],
            "verbal_features": {"summary": verbal["summary"]},
        }

        video_features = self._resolve_artifact(
            ctx["artifacts"].get("video_features")
        )
        if video_features:
            context["video_nvb"] = video_features
        else:
            self.logger.info(
                "No video NVB features in ctx — video analysis stage "
                "was skipped or disabled."
            )
            context["video_nvb"] = None

        return context

    def cleanup(self) -> None:
        if self._llm_backend is not None:
            self._llm_backend.cleanup()
            self._llm_backend = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
