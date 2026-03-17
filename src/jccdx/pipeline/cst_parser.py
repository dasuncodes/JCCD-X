"""
Concrete Syntax Tree (CST) parsing logic using Tree-Sitter.
Migrated and simplified from src/cst/cst_generator.py.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import tree_sitter_java
from tree_sitter import Language, Parser


@dataclass
class CSTNode:
    """Represents a node in the Concrete Syntax Tree."""

    node_type: str
    text: str = ""
    start_point: Tuple[int, int] = (0, 0)
    end_point: Tuple[int, int] = (0, 0)
    children: List["CSTNode"] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_subtree_types(self) -> Set[str]:
        """Get all node types in subtree."""
        types = {self.node_type}
        for child in self.children:
            types.update(child.get_subtree_types())
        return types

    def count_nodes(self) -> int:
        """Count total nodes in subtree."""
        count = 1
        for child in self.children:
            count += child.count_nodes()
        return count

    def get_depth(self) -> int:
        """Get maximum depth of subtree."""
        if not self.children:
            return 1
        return 1 + max(child.get_depth() for child in self.children)


@dataclass
class CST:
    """Concrete Syntax Tree representation of Java code."""

    root: CSTNode
    source_code: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_structural_signature(self) -> str:
        """Generate a structural signature for the CST."""
        return self._node_signature(self.root)

    def _node_signature(self, node: CSTNode) -> str:
        """Generate signature for a node and its subtree."""
        children_sig = "".join(
            f"({self._node_signature(child)})" for child in node.children
        )
        return f"{node.node_type}{children_sig}"


class CSTParser:
    """Generate Concrete Syntax Trees from Java source code."""

    def __init__(self):
        self._language = Language(tree_sitter_java.language())
        self._parser = Parser(self._language)

    def parse(self, code: str) -> CST:
        """Parse Java code into a CST."""
        tree = self._parser.parse(bytes(code, "utf-8"))
        root = self._convert_node(tree.root_node, code)
        return CST(root=root, source_code=code)

    def _convert_node(self, node, code: str) -> CSTNode:
        """Convert a Tree-Sitter node to CSTNode."""
        start_byte = node.start_byte
        end_byte = node.end_byte
        text = code[start_byte:end_byte]

        cst_node = CSTNode(
            node_type=node.type,
            text=text,
            start_point=(node.start_point[0], node.start_point[1]),
            end_point=(node.end_point[0], node.end_point[1]),
        )

        for child in node.children:
            cst_node.children.append(self._convert_node(child, code))

        cst_node.metadata = {
            "is_named": node.is_named,
            "has_error": node.has_error,
            "child_count": len(node.children),
        }

        return cst_node
