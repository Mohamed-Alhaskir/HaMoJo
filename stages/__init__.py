# Single source of truth for stage → output-subdirectory mapping.
# Imported by pipeline.py (checkpoint logic) and by each stage (own output dir),
# so the two can never disagree.
STAGE_OUTPUT_DIRS: dict[str, str] = {
    "ingest":         "01_ingest",
    "asr":            "02_asr",
    "features":       "03_features",
    "video_analysis": "04_video_analysis",
    "analysis":       "05_analysis",
    "report":         "07_report",
}
