"""
utils/vram_sampler.py
=====================
Lightweight VRAM watchdog. A daemon thread polls GPU memory usage and
appends one JSON-lines record per sample to disk, tagged with the current
pipeline stage. For Block 3 (Runtime and resource use), the maximum
``used_mib`` per stage is the reported peak VRAM footprint per condition.

Backends, in order of preference:
  1. pynvml (NVIDIA Management Library Python bindings)
  2. nvidia-smi subprocess
  3. None — log a warning and write nothing; the pipeline keeps running.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from pathlib import Path


class VRAMSampler:
    """Polls VRAM in a daemon thread and writes JSONL records.

    Usage:
        sampler = VRAMSampler(output_path, interval_s=1.0)
        sampler.start()
        try:
            for stage in pipeline:
                sampler.set_stage(stage.name)
                stage.run(...)
        finally:
            sampler.stop()
    """

    def __init__(
        self,
        output_path: str | Path,
        interval_s: float = 1.0,
        gpu_ids: list[int] | None = None,
        logger: logging.Logger | None = None,
    ):
        self.output_path = Path(output_path)
        self.interval_s = float(interval_s)
        self.gpu_ids = gpu_ids
        self.logger = logger or logging.getLogger(__name__)

        self._stage = "init"
        self._stage_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._backend = self._detect_backend()
        self._nvml = None  # initialised lazily inside the sampling thread

    # ── public ────────────────────────────────────────────────────────

    def set_stage(self, name: str) -> None:
        with self._stage_lock:
            self._stage = str(name)

    def start(self) -> None:
        if self._backend is None:
            self.logger.warning(
                "VRAMSampler: no GPU backend available (install pynvml or "
                "ensure nvidia-smi is on PATH) — VRAM will NOT be sampled."
            )
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text("", encoding="utf-8")
        self._thread = threading.Thread(
            target=self._loop, name="vram_sampler", daemon=True
        )
        self._thread.start()
        self.logger.info(
            f"VRAMSampler started ({self._backend}, "
            f"every {self.interval_s:.1f}s) -> {self.output_path}"
        )

    def stop(self) -> None:
        if self._thread is None and self._backend is None:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 3)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
        self.logger.info("VRAMSampler stopped.")

    # ── internals ─────────────────────────────────────────────────────

    def _detect_backend(self) -> str | None:
        try:
            import pynvml  # noqa: F401
            return "pynvml"
        except ImportError:
            pass
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=memory.used,index",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0:
                return "nvidia-smi"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return None

    def _read_samples(self) -> list[tuple[int, int]]:
        if self._backend == "pynvml":
            return self._read_pynvml()
        if self._backend == "nvidia-smi":
            return self._read_nvidia_smi()
        return []

    def _read_pynvml(self) -> list[tuple[int, int]]:
        try:
            if self._nvml is None:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
            count = self._nvml.nvmlDeviceGetCount()
            ids = self.gpu_ids if self.gpu_ids is not None else list(range(count))
            samples: list[tuple[int, int]] = []
            for i in ids:
                handle = self._nvml.nvmlDeviceGetHandleByIndex(i)
                info = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                samples.append((int(i), int(info.used // (1024 * 1024))))
            return samples
        except Exception as e:
            self.logger.debug(f"VRAMSampler pynvml read failed: {e}")
            return []

    def _read_nvidia_smi(self) -> list[tuple[int, int]]:
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=memory.used,index",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode != 0:
                return []
            samples: list[tuple[int, int]] = []
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        samples.append((int(parts[1]), int(parts[0])))
                    except ValueError:
                        continue
            if self.gpu_ids is not None:
                samples = [(i, m) for (i, m) in samples if i in self.gpu_ids]
            return samples
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            self.logger.debug(f"VRAMSampler nvidia-smi read failed: {e}")
            return []

    def _loop(self) -> None:
        with open(self.output_path, "a", encoding="utf-8") as fh:
            while not self._stop_event.is_set():
                ts = time.time()
                with self._stage_lock:
                    stage_name = self._stage
                for gpu_id, used_mib in self._read_samples():
                    fh.write(json.dumps({
                        "ts": round(ts, 3),
                        "stage": stage_name,
                        "gpu_id": gpu_id,
                        "used_mib": used_mib,
                    }) + "\n")
                fh.flush()
                self._stop_event.wait(self.interval_s)
