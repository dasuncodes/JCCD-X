from .cst_parser import parse_java_code

# Mapping Tree-sitter Java node types to our 15 standard generalized token types.
# Note: Tree-sitter Java grammar has specific names. This dictionary Maps them.
TOKEN_TYPE_MAP = {
    # Modifiers
    'modifiers': 'Modifier',
    'public': 'Modifier', 'private': 'Modifier', 'protected': 'Modifier',
    'static': 'Modifier', 'final': 'Modifier', 'abstract': 'Modifier', 
    'synchronized': 'Modifier', 'volatile': 'Modifier', 'transient': 'Modifier',
    
    # Identifiers
    'identifier': 'Identifier',
    'type_identifier': 'Identifier',
    
    # Operators
    '+': 'Operator', '-': 'Operator', '*': 'Operator', '/': 'Operator', '%': 'Operator',
    '=': 'Operator', '==': 'Operator', '!=': 'Operator', '<': 'Operator', '>': 'Operator',
    '<=': 'Operator', '>=': 'Operator', '&&': 'Operator', '||': 'Operator', '!': 'Operator',
    '++': 'Operator', '--': 'Operator', '&': 'Operator', '|': 'Operator', '^': 'Operator',
    '<<': 'Operator', '>>': 'Operator', '>>>': 'Operator', '+=': 'Operator', '-=': 'Operator',
    
    # Keywords
    'if': 'Keyword', 'else': 'Keyword', 'for': 'Keyword', 'while': 'Keyword', 'do': 'Keyword',
    'switch': 'Keyword', 'case': 'Keyword', 'default': 'Keyword', 'break': 'Keyword',
    'continue': 'Keyword', 'return': 'Keyword', 'try': 'Keyword', 'catch': 'Keyword',
    'finally': 'Keyword', 'throw': 'Keyword', 'throws': 'Keyword', 'class': 'Keyword',
    'interface': 'Keyword', 'enum': 'Keyword', 'implements': 'Keyword', 'extends': 'Keyword',
    'new': 'Keyword', 'this': 'Keyword', 'super': 'Keyword', 'instanceof': 'Keyword',
    
    # Literals
    'decimal_integer_literal': 'Literal',
    'hex_integer_literal': 'Literal',
    'octal_integer_literal': 'Literal',
    'binary_integer_literal': 'Literal',
    'decimal_floating_point_literal': 'Literal',
    'hex_floating_point_literal': 'Literal',
    'character_literal': 'Literal',
    'string_literal': 'Literal',
    'true': 'Literal',
    'false': 'Literal',
    'null_literal': 'Literal'
}

def map_node_to_type(node_type: str) -> str:
    """
    Maps a raw CST node type to one of the 15 generalized types.
    Defaults to 'Null' type if unmapped.
    """
    return TOKEN_TYPE_MAP.get(node_type, 'Null')

def abstract_cst(source_code: str) -> list[str]:
    """
    Performs Token-to-Type mapping on the given Java source code.
    Returns a sequence of abstracted types.
    """
    tree = parse_java_code(source_code)
    
    abstracted_tokens = []
    
    def traverse(node):
        # We generally map terminal nodes (leaves)
        if len(node.children) == 0:
            mapped_type = map_node_to_type(node.type)
            # Optional: Structural Masking - ignore specific syntax sugar like ';' or ','
            # if we wanted to focus strictly on logic. We map everything to maintain structure,
            # but classify unknown/punctuation as 'Null' which can be ignored or kept.
            if mapped_type != 'Null' or node.type in [';', '{', '}', '(', ')']:
                abstracted_tokens.append(mapped_type if mapped_type != 'Null' else node.type)
        else:
            for child in node.children:
                traverse(child)
                
    traverse(tree.root_node)
    
    # Filter out pure syntactic punctuation if structural masking is strict
    # For now, let's keep brackets to represent the "shape" as per the paper,
    # but map them generically to 'Structure' or just keep them.
    # We will map standard punctuation to 'Null' sequence marker.
    final_sequence = []
    for token in abstracted_tokens:
        if token in [';', '{', '}', '(', ')', '[', ']', '.', ',']:
            final_sequence.append('Null') # Treat as Null sequence integrity marker
        else:
            final_sequence.append(token)
            
    return final_sequence
