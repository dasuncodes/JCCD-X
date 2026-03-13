import tree_sitter_java as tsjava
from tree_sitter import Language, Parser

# Initialize the Java language and parser
JAVA_LANGUAGE = Language(tsjava.language())
parser = Parser(JAVA_LANGUAGE)

def parse_java_code(source_code: str):
    """
    Parses Java source code and returns the Concrete Syntax Tree (CST).
    The underlying tree-sitter generates a CST containing all structural markers.
    """
    tree = parser.parse(bytes(source_code, "utf8"))
    return tree

def extract_cst_nodes(node) -> list:
    """
    Recursively extracts all nodes from the Tree-sitter CST.
    Useful for inspecting the raw structure.
    """
    nodes = []
    
    def traverse(curr_node):
        nodes.append({
            "type": curr_node.type,
            "text": curr_node.text.decode('utf8') if curr_node.is_named else curr_node.type,
            "is_named": curr_node.is_named,
            "start_point": curr_node.start_point,
            "end_point": curr_node.end_point
        })
        for child in curr_node.children:
            traverse(child)
            
    traverse(node)
    return nodes

def get_cst_token_sequence(source_code: str) -> list[str]:
    """
    Returns a flat sequence of token types from the parsed CST,
    representing the structural format of the code.
    """
    tree = parse_java_code(source_code)
    nodes = extract_cst_nodes(tree.root_node)
    # Return the type sequence as the basic structural representation
    return [n["type"] for n in nodes]
