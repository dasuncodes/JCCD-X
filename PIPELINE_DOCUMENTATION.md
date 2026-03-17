# JCCD-X Pipeline Documentation

## Complete Clone Detection Pipeline

JCCD-X implements a **hybrid multi-stage pipeline** for Type-1, Type-2, and Type-3 code clone detection. The pipeline consists of **8 integrated steps** that process source code through normalization, structural analysis, feature extraction, and machine learning classification.

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        JCCD-X CLONE DETECTION PIPELINE                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────┐                                                        │
│  │ 1. Preprocessing │ → Remove comments, normalize whitespace               │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 2. CST Parsing   │ → Generate Concrete Syntax Trees (Tree-Sitter)        │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 3. Token         │ → Abstract literals, extract identifiers              │
│  │    Abstraction   │                                                        │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 4. Shingling     │ → Generate k-shingles (k=5) from tokens               │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 5. MinHash       │ → Compute 128-hash signature for Jaccard estimation   │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 6. LSH           │ → Candidate pair reduction (20 bands × 5 rows)        │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 7. Feature       │ → Compute 19 similarity features                      │
│  │    Extraction    │    • 7 String similarity                              │
│  │                  │    • 6 Token-level                                    │
│  │                  │    • 4 Structural (CST)                               │
│  │                  │    • 2 Complexity                                     │
│  └────────┬─────────┘                                                        │
│           ↓                                                                    │
│  ┌──────────────────┐                                                        │
│  │ 8. ML            │ → XGBoost classification (Type-3 detection)           │
│  │    Classification│    • Also: Logistic Regression, Decision Tree,        │
│  │                  │      Random Forest, KNN for comparison                │
│  └──────────────────┘                                                        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Implementation

### Step 1: Source Code Preprocessing and Normalization

**Purpose:** Normalize code for Type-1 (exact match) detection.

**Module:** `src/pipeline/preprocessing.py`

**Functions:**
- `remove_comments()` - Removes single-line (`//`) and multi-line (`/* */`) comments
- `normalize_whitespace()` - Standardizes whitespace (tabs → spaces, removes extra spaces)
- `normalize_source()` - Full normalization pipeline
- `rename_identifiers()` - Replaces identifiers with placeholders for Type-2 detection

**Example:**
```python
from src.pipeline.preprocessing import normalize_source, rename_identifiers

code = """
public class Test {
    // Comment
    void method() { int x = 5; }
}
"""

normalized = normalize_source(code)
# Output: "public class Test { void method() { int x = 5; } }"

renamed = rename_identifiers(normalized)
# Output: "public class VAR1 { void VAR2() { int VAR3 = VAR4; } }"
```

---

### Step 2: Concrete Syntax Tree (CST) Generation

**Purpose:** Parse Java code into structural representation for AST-based features.

**Module:** `src/pipeline/cst_parser.py`

**Classes:**
- `CSTParser` - Wrapper around Tree-Sitter Java parser
- `CST` - Concrete Syntax Tree container
- `CSTNode` - Individual tree node

**Features Extracted:**
- Tree depth
- Node count
- Structural signature
- Statement types

**Example:**
```python
from src.pipeline.cst_parser import CSTParser

parser = CSTParser()
cst = parser.parse("public class Test { void method() { if (x) { } } }")

print(f"Tree depth: {cst.root.get_depth()}")  # Output: 8
print(f"Node count: {cst.root.count_nodes()}")  # Output: 27
print(f"Signature: {cst.get_structural_signature()}")
```

---

### Step 3: Token Abstraction and Structural Representation

**Purpose:** Abstract code to focus on structure rather than specific values.

**Modules:**
- `src/pipeline/token_abstraction.py` - Literal abstraction
- `src/pipeline/tokenizer.py` - Typed tokenization

**Functions:**
- `abstract_tokens()` - Replaces literals with placeholders:
  - Strings → `<STR>`
  - Numbers → `<NUM>`
  - Characters → `<CHAR>`

**Token Types:**
- `KEYWORD` - Java keywords (if, for, while, etc.)
- `IDENTIFIER` - Variable/method names
- `LITERAL` - String, numeric, character literals
- `OPERATOR` - Arithmetic, logical, comparison operators
- `DELIMITER` - Braces, parentheses, semicolons

**Example:**
```python
from src.pipeline.token_abstraction import abstract_tokens
from src.pipeline.tokenizer import CodeTokenizer

code = 'String name = "John"; int age = 25;'

abstracted = abstract_tokens(code)
# Output: 'String name = <STR>; int age = <NUM>;'

tokenizer = CodeTokenizer()
tokens = tokenizer.tokenize(code)
# Output: [Token('String', KEYWORD), Token('name', IDENTIFIER), ...]
```

---

### Step 4: Shingling-Based Feature Representation

**Purpose:** Generate k-gram features for similarity estimation.

**Module:** `src/pipeline/shingling.py`

**Functions:**
- `tokenize_simple()` - Whitespace-based tokenization
- `generate_shingles()` - Create k-shingles (default k=5)
- `generate_shingle_set()` - Unique shingles set

**Example:**
```python
from src.pipeline.shingling import tokenize_simple, generate_shingles

code = "public void method() { return true; }"
tokens = tokenize_simple(code)
# Output: ['public', 'void', 'method()', '{', 'return', 'true;', '}']

shingles = generate_shingles(tokens, k=5)
# Output: [('public', 'void', 'method()', '{', 'return'),
#          ('void', 'method()', '{', 'return', 'true;'),
#          ('method()', '{', 'return', 'true;', '}')]
```

---

### Step 5: MinHash Signature Generation

**Purpose:** Create compact signatures for efficient Jaccard similarity estimation.

**Module:** `src/pipeline/minhash.py`

**Classes:**
- `MinHasher` - Generates 128-hash signatures

**Algorithm:**
- Uses MD5 hashing with salt-based permutation
- Signature length: 128 hashes
- Estimates Jaccard similarity in O(n) time

**Example:**
```python
from src.pipeline.minhash import MinHasher, estimate_jaccard

minhasher = MinHasher(num_hashes=128)

shingles1 = {("a", "b", "c"), ("b", "c", "d")}
shingles2 = {("a", "b", "c"), ("x", "y", "z")}

sig1 = minhasher.compute_signature(shingles1)
sig2 = minhasher.compute_signature(shingles2)

similarity = estimate_jaccard(sig1, sig2)
# Output: ~0.33 (actual Jaccard: 1/3)
```

---

### Step 6: Locality Sensitive Hashing (LSH) for Candidate Reduction

**Purpose:** Reduce O(n²) comparisons to O(n) by filtering candidate pairs.

**Module:** `src/pipeline/lsh.py`

**Classes:**
- `LSH` - Band-based LSH implementation

**Configuration:**
- Bands: 20
- Rows per band: 5
- Total signature length: 100 (20 × 5)

**Algorithm:**
- Divides MinHash signature into bands
- Documents sharing a band bucket become candidates
- Threshold: ~0.5 similarity (tunable via bands/rows)

**Example:**
```python
from src.pipeline.lsh import LSH, find_all_candidates

lsh = LSH(num_bands=20, rows_per_band=5)

# Add documents
lsh.add_signature("doc1", signature1)
lsh.add_signature("doc2", signature2)

# Find candidates
candidates = lsh.query_candidates(query_signature)
all_pairs = find_all_candidates(lsh)
```

---

### Step 7: Feature Extraction (19 Feature Types)

**Purpose:** Compute comprehensive similarity features for ML classification.

**Module:** `src/pipeline/similarity_features.py`

**Feature Categories:**

#### 7.1 String Similarity (7 features)
| Feature | Description | Range |
|---------|-------------|-------|
| `lev_distance` | Levenshtein edit distance | [0, ∞) |
| `lev_ratio` | Normalized Levenshtein similarity | [0, 1] |
| `norm_lev_distance` | Normalized edit distance | [0, 1] |
| `jaro` | Jaro similarity | [0, 1] |
| `jaro_winkler` | Jaro-Winkler similarity (prefix boost) | [0, 1] |
| `dice` | Dice coefficient (token sets) | [0, 1] |
| `jaccard` | Jaccard similarity (token sets) | [0, 1] |

#### 7.2 Token-Level Features (6 features)
| Feature | Description | Range |
|---------|-------------|-------|
| `token_overlap` | Token overlap ratio | [0, 1] |
| `identifier_similarity` | Identifier Dice similarity | [0, 1] |
| `literal_similarity` | Literal Dice similarity | [0, 1] |
| `token_count_ratio` | Token count ratio | [0, 1] |
| `identifier_overlap` | Identifier overlap ratio | [0, 1] |
| `literal_overlap` | Literal overlap ratio | [0, 1] |

#### 7.3 Structural Features - CST (4 features)
| Feature | Description | Range |
|---------|-------------|-------|
| `ast_node_similarity` | AST node type Dice similarity | [0, 1] |
| `ast_depth_diff_norm` | Normalized tree depth difference | [0, 1] |
| `subtree_similarity` | Structural signature match | [0, 1] |
| `statement_similarity` | Statement type overlap | [0, 1] |

#### 7.4 Size/Complexity Features (2 features)
| Feature | Description | Range |
|---------|-------------|-------|
| `line_count_ratio` | Line count ratio | [0, 1] |
| `cyclomatic_diff_norm` | Normalized cyclomatic complexity difference | [0, 1] |

**Example:**
```python
from src.pipeline.similarity_features import compute_similarity_features
from src.pipeline.cst_parser import CSTParser

parser = CSTParser()
cst1 = parser.parse(code1)
cst2 = parser.parse(code2)

features = compute_similarity_features(code1, code2, cst1, cst2)
# Returns dict with all 19 features
```

---

### Step 8: Machine Learning-Based Clone Classification

**Purpose:** Classify candidate pairs as clones (Type-3) or non-clones.

**Modules:**
- `src/models/model_registry.py` - Model management
- `src/pipeline/hybrid_detector.py` - Detection orchestration

**Models:**
| Model | Role | Configuration |
|-------|------|---------------|
| **XGBoost** ★ | Primary classifier | max_depth=10, n_estimators=200 |
| Logistic Regression | Baseline | max_iter=1000 |
| Decision Tree | Baseline | Unlimited depth |
| Random Forest | Ensemble comparison | 100 trees |
| K-Nearest Neighbors | Instance-based | k=5, distance weighting |

**Training:**
- 10-fold Stratified Cross-Validation
- StandardScaler feature normalization
- Random state: 42 (reproducibility)

**Detection Flow:**
```python
from src.pipeline.hybrid_detector import HybridDetector

detector = HybridDetector()
fragments = [
    {"id": "1", "code": "public void test() {...}"},
    {"id": "2", "code": "public void test() {...}"},
]

# Multi-stage detection:
# 1. Type-1: Exact hash match
# 2. Type-2: Abstract hash match
# 3. Type-3: ML classification on LSH candidates
results = detector.detect_clones(fragments, model=trained_model, scaler=scaler)
```

---

## Multi-Stage Detection Strategy

JCCD-X uses a **cascading detection approach**:

```
┌─────────────────────────────────────────────────────────────┐
│                    CLONE DETECTION FLOW                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input: Code Fragments                                       │
│         ↓                                                    │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ Stage 1: Type-1 Detection (Exact Match)             │    │
│  │ - Normalize source (remove comments, whitespace)    │    │
│  │ - Compute MD5 hash                                  │    │
│  │ - Match identical hashes → CLONE                    │    │
│  └─────────────────────────────────────────────────────┘    │
│         ↓ (no match)                                         │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ Stage 2: Type-2 Detection (Renamed Identifiers)     │    │
│  │ - Rename identifiers to placeholders                │    │
│  │ - Compute MD5 hash                                  │    │
│  │ - Match identical hashes → CLONE                    │    │
│  └─────────────────────────────────────────────────────┘    │
│         ↓ (no match)                                         │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ Stage 3: Type-3 Detection (ML Classification)       │    │
│  │ - Generate shingles → MinHash → LSH                 │    │
│  │ - Extract 19 similarity features                    │    │
│  │ - XGBoost classification → CLONE / NON-CLONE        │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Running the Pipeline

### Option 1: Full Pipeline Script

```bash
# Train models + Run experiments + Generate visualizations
./scripts/run_pipeline.sh
```

### Option 2: Individual Steps

```bash
# Step 1: Train all 5 models
poetry run python scripts/train_all_models.py \
    --dataset data/processed/type3_vs_others.csv \
    --output models/

# Step 2: Generate visualizations
poetry run python scripts/generate_model_visualizations.py \
    --models-dir models/trained_models/ \
    --dataset data/processed/type3_vs_others.csv \
    --output results/visualizations/

# Step 3: Run experiments (ablation studies)
poetry run python run_experiment.py \
    --experiment full_system \
    --output_dir experiments/
```

### Option 3: Verify Pipeline

```bash
# Verify all 8 steps are working
poetry run python scripts/verify_pipeline.py
```

---

## Output Files

### Trained Models
```
models/
├── trained_models/
│   ├── xgboost_model.joblib      # Primary model
│   ├── xgboost_scaler.joblib
│   ├── logistic_regression_model.joblib
│   ├── decision_tree_model.joblib
│   ├── random_forest_model.joblib
│   └── knn_model.joblib
├── model_comparison.csv           # Performance comparison
├── detailed_metrics.json          # Detailed metrics per model
├── comparison_report.txt          # Text summary
└── training_metadata.json         # Training configuration
```

### Visualizations
```
results/visualizations/
├── confusion_matrices_all_models.png
├── confusion_matrix_xgboost.png
├── confusion_matrix_logistic_regression.png
├── confusion_matrix_decision_tree.png
├── confusion_matrix_random_forest.png
├── confusion_matrix_knn.png
├── roc_curves_comparison.png
├── pr_curves_comparison.png
├── feature_importance_xgboost.png
├── feature_importance_random_forest.png
├── feature_importance_decision_tree.png
├── metric_comparison_accuracy.png
├── metric_comparison_precision.png
├── metric_comparison_recall.png
├── metric_comparison_f1.png
├── metric_comparison_roc_auc.png
└── metric_comparison_pr_auc.png
```

### Experiment Results
```
experiments/
├── full_system/
│   ├── metrics.csv
│   └── metrics_std.csv
├── no_cst/
│   ├── metrics.csv
│   └── metrics_std.csv
├── no_lsh/
│   └── runtime.csv
├── no_ml/
│   └── metrics.csv
└── feature_ablation/
    ├── string_removed/
    ├── token_removed/
    ├── structural_removed/
    ├── complexity_removed/
    └── ablation_summary.csv
```

---

## Performance Benchmarks

| Dataset Size | Feature Extraction | Model Training (10-fold CV) | Total Pipeline |
|--------------|-------------------|----------------------------|----------------|
| 10,000 pairs | ~30 seconds | ~25 seconds | ~1 minute |
| 50,000 pairs | ~2 minutes | ~2 minutes | ~5 minutes |
| 100,000 pairs | ~5 minutes | ~5 minutes | ~12 minutes |

*Note: Times vary based on CPU cores and dataset complexity*

---

## References

1. **Tree-Sitter Java:** https://github.com/tree-sitter/tree-sitter-java
2. **MinHash Algorithm:** Broder, A. Z. (1997). On the resemblance and containment of documents.
3. **LSH:** Indyk, P., & Motwani, R. (1998). Approximate nearest neighbors: towards removing the curse of dimensionality.
4. **XGBoost:** Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
