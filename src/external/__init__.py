"""
External clone detector integration module.
Runs external tools and parses their output.
"""

from .clone_detector_runner import (
    CloneDetectorRunner,
    DetectionConfig,
    run_clone_detector,
)
from .pairs_exporter import (
    ClonePairsExporter,
    create_pairs_dataframe,
    export_pairs,
    filter_pairs,
    load_pairs_csv,
    merge_pairs,
)
from .xml_parser import (
    ClonePair,
    CloneXMLParser,
    parse_and_save,
    parse_clone_xml,
)

__all__ = [
    "DetectionConfig",
    "CloneDetectorRunner",
    "run_clone_detector",
    "ClonePair",
    "CloneXMLParser",
    "parse_clone_xml",
    "parse_and_save",
    "ClonePairsExporter",
    "export_pairs",
    "create_pairs_dataframe",
    "load_pairs_csv",
    "filter_pairs",
    "merge_pairs",
]
