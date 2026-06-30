"""
Evaluation metrics for label-noise detection.

Tracks:
  - Number of errors discovered
  - Precision of detections
  - Resource efficiency (GPU hours, human hours per error)
"""

import time
from typing import Dict
from dataclasses import dataclass, field


@dataclass
class ResourceTracker:
    """Track computational and human resources consumed."""

    gpu_hours: float = 0.0
    cpu_hours: float = 0.0
    human_hours: float = 0.0
    wall_clock_start: float = 0.0
    wall_clock_end: float = 0.0
    stage_times: Dict[str, float] = field(default_factory=dict)
    gpu_type: str = "unknown"

    def start(self):
        self.wall_clock_start = time.time()

    def stop(self):
        self.wall_clock_end = time.time()

    def record_stage(self, stage_name: str, elapsed_seconds: float, gpu_count: int = 1):
        """Record time spent on a pipeline stage."""
        self.stage_times[stage_name] = elapsed_seconds
        self.gpu_hours += (elapsed_seconds / 3600.0) * gpu_count

    def add_human_hours(self, hours: float):
        self.human_hours += hours

    @property
    def total_wall_time_hours(self) -> float:
        return (self.wall_clock_end - self.wall_clock_start) / 3600.0

    def summary(self) -> Dict:
        return {
            "gpu_hours": round(self.gpu_hours, 2),
            "cpu_hours": round(self.cpu_hours, 2),
            "human_hours": round(self.human_hours, 2),
            "wall_clock_hours": round(self.total_wall_time_hours, 2),
            "stage_times_seconds": {
                k: round(v, 1) for k, v in self.stage_times.items()
            },
            "gpu_type": self.gpu_type,
        }


@dataclass
class DetectionMetrics:
    """Metrics for the label-noise detection results."""

    total_samples_analyzed: int = 0
    total_flagged: int = 0
    total_confirmed_errors: int = 0
    total_reviewed: int = 0

    # Precision = confirmed errors / reviewed samples
    @property
    def precision(self) -> float:
        if self.total_reviewed == 0:
            return 0.0
        return self.total_confirmed_errors / self.total_reviewed

    # Recall-like: what fraction of the dataset did we find errors in
    @property
    def error_discovery_rate(self) -> float:
        if self.total_samples_analyzed == 0:
            return 0.0
        return self.total_confirmed_errors / self.total_samples_analyzed

    def summary(self) -> Dict:
        return {
            "total_samples_analyzed": self.total_samples_analyzed,
            "total_flagged": self.total_flagged,
            "total_reviewed": self.total_reviewed,
            "total_confirmed_errors": self.total_confirmed_errors,
            "precision": round(self.precision, 4),
            "error_discovery_rate": round(self.error_discovery_rate, 6),
        }



