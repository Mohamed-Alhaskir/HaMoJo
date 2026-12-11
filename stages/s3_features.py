"""
Stage 3: Feature Extraction
=============================
Computes the interaction metrics the LLM sees (LUCAS item H, pass 5) from the
diarized transcript: per speaker the share of speaking time, turn count and
average turn length; the total speaking time; the number of pauses and of
interruptions.


Profile assembly (combining transcript, verbal features, and video features
into a single LLM-ready context) is handled by Stage 5 (LLMAnalysisStage),
which saves an assembled_context.json for auditability before building
the prompt.
"""

from pathlib import Path

from stages import STAGE_OUTPUT_DIRS
from stages.base import BaseStage
from utils.artifact_io import save_artifact


class FeatureExtractionStage(BaseStage):
    """Extract interaction features from the diarized transcript."""

    def run(self, ctx: dict) -> dict:
        cfg = self._get_stage_config("features")
        output_dir = Path(ctx["output_base"]) / STAGE_OUTPUT_DIRS["features"]
        output_dir.mkdir(parents=True, exist_ok=True)


        transcript = self._resolve_artifact(ctx["artifacts"]["transcript"])

        features = {}

        # ---- Verbal / interaction features ----
        verbal_cfg = cfg.get("verbal", {})
        features["verbal"] = self._extract_verbal_features(transcript, verbal_cfg)
        self.logger.info(
            f"Verbal features: {len(features['verbal']['summary']['speakers'])} speakers"
        )

        # ---- Save features ----
        features_path = output_dir / "features.json"
        save_artifact(features, features_path, description="features", logger_instance=self.logger, default=str)

        ctx["artifacts"]["features"] = features
        ctx["artifacts"]["features_path"] = str(features_path)

        self.logger.info("Feature extraction complete")
        return ctx

    # ------------------------------------------------------------------
    # Verbal / interaction features
    # ------------------------------------------------------------------
    def _extract_verbal_features(self, transcript: list[dict], cfg: dict) -> dict:
        """The interaction metrics shown to the LLM (LUCAS item H, pass 5)."""
        pause_threshold = cfg.get("pause_threshold_s", 2.0)

        # Group consecutive segments by speaker into "turns"
        turns = []
        for seg in transcript:
            if turns and seg["speaker"] == turns[-1]["speaker"]:
                turns[-1]["end"] = seg["end"]
            else:
                turns.append({"speaker": seg["speaker"], "start": seg["start"], "end": seg["end"]})

        # Speaking time per speaker, summed over rounded turn durations
        speakers = {}
        for turn in turns:
            sp = speakers.setdefault(turn["speaker"], {"turn_count": 0, "total_duration_s": 0})
            sp["turn_count"] += 1
            sp["total_duration_s"] += round(turn["end"] - turn["start"], 2)

        total_duration = sum(s["total_duration_s"] for s in speakers.values())
        speaker_stats = {}
        for sp_name, sp_data in speakers.items():
            duration = round(sp_data["total_duration_s"], 2)
            speaker_stats[sp_name] = {
                "turn_count": sp_data["turn_count"],
                "speaking_ratio": round(duration / total_duration, 3) if total_duration > 0 else 0,
                "avg_turn_duration_s": round(duration / sp_data["turn_count"], 2),
            }

        gaps = [turns[i]["start"] - turns[i - 1]["end"] for i in range(1, len(turns))]
        pauses = sum(1 for gap in gaps if gap >= pause_threshold)
        # Interruption: the next turn starts more than 0.3 s before the previous one ends
        interruptions = sum(1 for gap in gaps if -gap > 0.3) if cfg.get("compute_interruptions", True) else 0

        return {
            "summary": {
                "total_duration_s": round(total_duration, 2),
                "meaningful_pauses": pauses,
                "interruptions": interruptions,
                "speakers": speaker_stats,
            }
        }
