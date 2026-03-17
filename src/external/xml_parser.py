"""
Parse XML output from external clone detection tool.
Extracts clone pair information for further analysis.
"""

import os
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from typing import List, Optional


@dataclass
class ClonePair:
    """Represents a detected clone pair."""

    pair_id: str
    clone_class: int
    file1: str
    start_line1: int
    end_line1: int
    file2: str
    start_line2: int
    end_line2: int
    similarity: float = 1.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


class CloneXMLParser:
    """
    Parse clone_classes.xml output from external detector.
    """

    def __init__(self, xml_path: str):
        """
        Initialize parser.

        Args:
            xml_path: Path to clone_classes.xml file.
        """
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XML file not found: {xml_path}")

        self.xml_path = xml_path
        self.tree: Optional[ET.ElementTree] = None
        self.root: Optional[ET.Element] = None
        self.clone_pairs: List[ClonePair] = []

    def parse(self) -> List[ClonePair]:
        """
        Parse XML and extract clone pairs.

        Returns:
            List of ClonePair objects.
        """
        print(f"Parsing XML: {self.xml_path}")

        self.tree = ET.parse(self.xml_path)
        self.root = self.tree.getroot()

        self.clone_pairs = []
        pair_id = 0

        # Find all clone classes
        for clone_class in self.root.findall(".//clone_class"):
            class_id = clone_class.get("id", "0")

            # Find all fragments in this clone class
            fragments = clone_class.findall(".//fragment")

            # Create pairs from all fragment combinations
            for i, frag1 in enumerate(fragments):
                for frag2 in fragments[i + 1 :]:
                    pair = self._create_pair(
                        pair_id=pair_id,
                        class_id=int(class_id),
                        fragment1=frag1,
                        fragment2=frag2,
                    )
                    if pair:
                        self.clone_pairs.append(pair)
                        pair_id += 1

        print(f"Extracted {len(self.clone_pairs)} clone pairs")
        return self.clone_pairs

    def _create_pair(
        self,
        pair_id: int,
        class_id: int,
        fragment1: ET.Element,
        fragment2: ET.Element,
    ) -> Optional[ClonePair]:
        """
        Create ClonePair from two fragment elements.

        Args:
            pair_id: Unique pair identifier.
            class_id: Clone class identifier.
            fragment1: First fragment element.
            fragment2: Second fragment element.

        Returns:
            ClonePair object or None if invalid.
        """
        try:
            # Extract file1 info
            file1 = fragment1.find("file")
            start1 = fragment1.find("start_line")
            end1 = fragment1.find("end_line")

            # Extract file2 info
            file2 = fragment2.find("file")
            start2 = fragment2.find("start_line")
            end2 = fragment2.find("end_line")

            # Get similarity if available
            similarity = 1.0
            sim_elem = fragment1.find("similarity")
            if sim_elem is not None and sim_elem.text:
                similarity = float(sim_elem.text)

            return ClonePair(
                pair_id=f"pair_{pair_id}",
                clone_class=class_id,
                file1=file1.text if file1 is not None else "",
                start_line1=int(start1.text) if start1 is not None else 0,
                end_line1=int(end1.text) if end1 is not None else 0,
                file2=file2.text if file2 is not None else "",
                start_line2=int(start2.text) if start2 is not None else 0,
                end_line2=int(end2.text) if end2 is not None else 0,
                similarity=similarity,
            )
        except (ValueError, AttributeError) as e:
            print(f"Warning: Could not parse fragment pair: {e}")
            return None

    def get_statistics(self) -> dict:
        """
        Get clone detection statistics.

        Returns:
            Dictionary of statistics.
        """
        if not self.clone_pairs:
            self.parse()

        # Count unique files
        files = set()
        for pair in self.clone_pairs:
            files.add(pair.file1)
            files.add(pair.file2)

        # Count clone classes
        classes = set(pair.clone_class for pair in self.clone_pairs)

        return {
            "total_pairs": len(self.clone_pairs),
            "unique_files": len(files),
            "clone_classes": len(classes),
            "xml_file": self.xml_path,
        }

    def print_statistics(self):
        """Print detection statistics."""
        stats = self.get_statistics()

        print("\n" + "=" * 60)
        print("CLONE DETECTION STATISTICS")
        print("=" * 60)
        print(f"Total clone pairs: {stats['total_pairs']}")
        print(f"Unique files involved: {stats['unique_files']}")
        print(f"Clone classes: {stats['clone_classes']}")
        print(f"XML file: {stats['xml_file']}")
        print("=" * 60)


def parse_clone_xml(xml_path: str) -> List[ClonePair]:
    """
    Convenience function to parse clone XML.

    Args:
        xml_path: Path to clone_classes.xml

    Returns:
        List of ClonePair objects.
    """
    parser = CloneXMLParser(xml_path)
    return parser.parse()


def parse_and_save(xml_path: str, output_csv: str) -> List[ClonePair]:
    """
    Parse XML and save to CSV.

    Args:
        xml_path: Path to clone_classes.xml
        output_csv: Path to output CSV file.

    Returns:
        List of ClonePair objects.
    """
    parser = CloneXMLParser(xml_path)
    pairs = parser.parse()

    # Save to CSV
    import pandas as pd

    df = pd.DataFrame([p.to_dict() for p in pairs])
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"Saved {len(pairs)} pairs to {output_csv}")

    return pairs
