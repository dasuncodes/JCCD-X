"""
Run external clone detection tool on Java repositories.
Executes the detector and captures output for further processing.
"""

import os
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DetectionConfig:
    """Configuration for external clone detector."""

    # Tool path
    tool_path: str = "nicad"

    # Detection parameters
    min_lines: int = 5
    max_gap: int = 5
    threshold: float = 0.70

    # Language
    language: str = "java"

    # Output
    output_dir: str = "nicad_output"
    output_format: str = "xml"

    def build_command(self, source_dir: str) -> List[str]:
        """
        Build command line arguments.

        Args:
            source_dir: Path to source code directory.

        Returns:
            List of command arguments.
        """
        return [
            self.tool_path,
            "functions",
            self.language,
            source_dir,
            f"--minlines={self.min_lines}",
            f"--maxgap={self.max_gap}",
            f"--threshold={self.threshold}",
            f"--output={self.output_dir}",
            f"--format={self.output_format}",
        ]


class CloneDetectorRunner:
    """
    Execute external clone detection tool and manage output.
    """

    def __init__(self, config: Optional[DetectionConfig] = None):
        """
        Initialize runner.

        Args:
            config: Detection configuration.
        """
        self.config = config or DetectionConfig()
        self.output_dir: Optional[str] = None
        self.xml_path: Optional[str] = None

    def run(
        self,
        source_dir: str,
        output_dir: Optional[str] = None,
        wait: bool = True,
    ) -> subprocess.Popen:
        """
        Run clone detection on source directory.

        Args:
            source_dir: Path to Java source code.
            output_dir: Override output directory.
            wait: Wait for completion.

        Returns:
            Process handle.
        """
        if output_dir:
            self.config.output_dir = output_dir

        # Create output directory
        os.makedirs(self.config.output_dir, exist_ok=True)
        self.output_dir = self.config.output_dir

        # Build command
        cmd = self.config.build_command(source_dir)

        print(f"Running clone detector...")
        print(f"Source: {source_dir}")
        print(f"Output: {self.output_dir}")
        print(f"Command: {' '.join(cmd)}")

        # Run process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if wait:
            stdout, stderr = process.communicate()

            if process.returncode != 0:
                raise RuntimeError(f"Clone detection failed: {stderr}")

            print(f"Detection completed successfully")
            print(f"Output: {stdout}")

            # Set XML path
            self.xml_path = os.path.join(self.output_dir, "clone_classes.xml")

        return process

    def get_output_files(self) -> dict:
        """
        Get paths to output files.

        Returns:
            Dictionary of output file paths.
        """
        if not self.output_dir:
            return {}

        return {
            "xml": os.path.join(self.output_dir, "clone_classes.xml"),
            "html": os.path.join(self.output_dir, "index.html"),
            "log": os.path.join(self.output_dir, "nicad.log"),
        }

    def xml_available(self) -> bool:
        """Check if XML output is available."""
        if self.xml_path:
            return os.path.exists(self.xml_path)
        return False


def run_clone_detector(
    source_dir: str,
    output_dir: str,
    min_lines: int = 5,
    max_gap: int = 5,
    threshold: float = 0.70,
    language: str = "java",
    tool_path: str = "nicad",
) -> str:
    """
    Convenience function to run clone detector.

    Args:
        source_dir: Path to source code.
        output_dir: Output directory.
        min_lines: Minimum clone lines.
        max_gap: Maximum gap between lines.
        threshold: Similarity threshold.
        language: Source language.
        tool_path: Path to detector tool.

    Returns:
        Path to XML output file.
    """
    config = DetectionConfig(
        tool_path=tool_path,
        min_lines=min_lines,
        max_gap=max_gap,
        threshold=threshold,
        language=language,
        output_dir=output_dir,
    )

    runner = CloneDetectorRunner(config)
    runner.run(source_dir, wait=True)

    return runner.xml_path
