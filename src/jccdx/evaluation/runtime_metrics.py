"""
Runtime metrics and performance measurement for the pipeline.
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional


@dataclass
class RuntimeMetrics:
    """Container for runtime metrics."""

    # Stage times
    preprocessing_time: float = 0.0
    candidate_generation_time: float = 0.0
    feature_extraction_time: float = 0.0
    model_training_time: float = 0.0
    evaluation_time: float = 0.0

    # Total time
    total_time: float = 0.0

    # Efficiency metrics
    total_pairs: int = 0
    candidate_pairs: int = 0
    reduction_ratio: float = 0.0

    # Memory (optional, in MB)
    memory_usage_mb: float = 0.0

    # Timestamps
    start_time: str = ""
    end_time: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, output_path: str):
        """Save metrics to JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write(self.to_json())


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = "Block"):
        self.name = name
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time

    def __str__(self):
        return f"{self.name}: {self.elapsed:.4f}s"


def measure_pipeline_runtime(
    pipeline_func,
    *args,
    measure_memory: bool = False,
    **kwargs,
) -> tuple:
    """
    Measure runtime of a pipeline function.

    Args:
        pipeline_func: Function to measure
        *args: Arguments to pass to function
        measure_memory: Whether to measure memory usage
        **kwargs: Keyword arguments to pass to function

    Returns:
        Tuple of (result, RuntimeMetrics)
    """
    metrics = RuntimeMetrics(
        start_time=datetime.now().isoformat(),
    )

    start_total = time.time()

    try:
        result = pipeline_func(*args, **kwargs)
    finally:
        end_total = time.time()
        metrics.total_time = end_total - start_total
        metrics.end_time = datetime.now().isoformat()

    return result, metrics


def get_memory_usage_mb() -> float:
    """
    Get current memory usage in MB.

    Returns:
        Memory usage in MB
    """
    try:
        import psutil

        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        # Fallback: try to read from /proc on Linux
        try:
            with open(f"/proc/{os.getpid()}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        # Value is in kB
                        return float(line.split()[1]) / 1024
        except Exception:
            pass
        return 0.0


def format_time(seconds: float) -> str:
    """
    Format time in human-readable format.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string (e.g., "1h 23m 45s")
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def compare_runtimes(
    baseline_metrics: RuntimeMetrics,
    optimized_metrics: RuntimeMetrics,
) -> Dict[str, Any]:
    """
    Compare two runtime measurements.

    Args:
        baseline_metrics: Baseline runtime metrics
        optimized_metrics: Optimized runtime metrics

    Returns:
        Comparison dictionary
    """
    baseline_time = baseline_metrics.total_time
    optimized_time = optimized_metrics.total_time

    if baseline_time > 0:
        speedup = baseline_time / optimized_time if optimized_time > 0 else float("inf")
        improvement = (baseline_time - optimized_time) / baseline_time * 100
    else:
        speedup = 1.0
        improvement = 0.0

    return {
        "baseline_time": baseline_time,
        "optimized_time": optimized_time,
        "speedup": speedup,
        "improvement_percentage": improvement,
        "time_saved": baseline_time - optimized_time,
    }
