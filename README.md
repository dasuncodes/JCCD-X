# JCCD-X: Advanced Hybrid Framework for Scalable Java Code Clone Detection

JCCD-X is a robust, hybrid architecture designed for detecting code clones across academic repositories, specifically targeting heavily obfuscated code ("plagiarism-hiding transformations"). It scales efficiently by combining structural abstraction, Locality-Sensitive Hashing (LSH), and XGBoost-based predictive classification.

## Core Phases Outline
1. **Source Code Preprocessing**: Uses NiCad-style pretty-printing to normalize formatting and remove comments.
2. **Concrete Syntax Analysis**: Preserves stylistic markers (delimiters, brackets) alongside grammar structure via Tree-sitter ASTs.
3. **Structural Abstraction & Masking**: Maps the raw Java nodes down into 15 logical types (e.g. `Identifier`, `Modifier`, `Keyword`) to prevent false negatives from simple variable renaming.
4. **Probabilistic Candidate Filtering**: Converts the token abstractions to sequences and runs an $O(N)$ MinHash LSH filter to discard pairs outside a structural overlap threshold (0.7-0.8 Jaccard).
5. **Hybrid Detection Engine**: Passes exact textual clones to a deterministic LCS matcher, and runs LSH candidates through a 6D-metrics XGBoost classifier.
6. **Unified Evaluation & Visuals**: Extracts 10+ performance metrics and generates a rich suite of visualizations (ROC/PR curves, confusion matrices, etc.) to diagnose model health.

---

## Performance Metrics & Visualizations

The framework provides a comprehensive evaluation suite to measure detection quality and system scalability.

### Performance Metrics
- **Primary Classification**: Accuracy, Precision, Recall, F1-Score, False Positive Rate (FPR), False Negative Rate (FNR), and Specificity.
- **Scalability**: Candidate Reduction Ratio (LSH effectiveness), Execution Time, and Memory Usage.
- **Robustness**: Kill Rates across various mutation levels (Lexical, Formatting, Structural, Semantic).

### Visualizations
All diagrams are automatically generated and saved to the `visualizations/` directory:
- **Classification Performance**: Confusion Matrix, Precision-Recall Curve, ROC Curve.
- **Comparative Analysis**: F1/Recall/Precision across clone types and baselines.
- **Scalability**: Execution time vs. repository size, Candidate reduction ratios.
- **Model Diagnostics**: XGBoost Feature Importance (Levenshtein, Jaro-Winkler, etc.), Ablation study impacts.

---

## Getting Started Guide

This guide walks you through the steps to run the JCCD-X pipeline from raw data extraction to classification and evaluation.

### Prerequisites
Ensure you have the required dependencies installed via Poetry.
```bash
poetry install
```

### Step 1: Dataset Preparation and Hard Negative Mining
The first step is to process the raw `bigclonebench.jsonl` dataset, apply hard negative mining logic, and split the data into training, validation, and testing sets.

Run the preprocessing script:
```bash
poetry run python data_processing/dataset_prep.py
```
*Expected Output:* The script will generate three files (`train.jsonl`, `val.jsonl`, `test.jsonl`) inside the `dataset/splits` directory containing the appropriately paired and balanced candidate pairs.

### Step 2: Running the Framework (Ablation Driver)
The `ablation.py` script serves as the primary driver for the multi-phase pipeline. It is fully functional and performs the entire model lifecycle:
1. Loads the processed dataset splits.
2. Extracts features across training and testing splits.
3. Automatically trains the XGBoost Classifier using the training data.
4. Predicts labels on the test set and outputs a comprehensive suite of IR metrics (Precision, Recall, F1, Accuracy, FPR, FNR, Spec, etc.).
5. Generates high-fidelity diagrams for diagnostics and reporting.

To execute the baseline pipeline (CST Parser + MinHash LSH + XGBoost Depth 32) alongside three ablation study variations, run:
```bash
poetry run python evaluation/ablation.py
```

### Step 3: Integrating Components Independently
If you wish to test individual components of the pipeline independently, you can import them into your own Python scripts or Jupyter Notebooks:

#### A. Testing the Parser & Abstraction
```python
from parser.cst_parser import get_cst_token_sequence
from parser.abstraction import abstract_cst
from parser.normalizer import get_normalized_lines

java_code = "public void foo() { int x = 5; }"
abstracted_tokens = abstract_cst(java_code)
print(abstracted_tokens) 
# Evaluates to 15 standard generalized types like ['Modifier', 'Null', 'Identifier', ...]
```

#### B. Testing the MinHash LSH
```python
from lsh.minhash_lsh import MinHashLSH

lsh = MinHashLSH(num_perm=128, num_bands=16, shingle_size=3)
sig1 = lsh.compute_signature(abstracted_tokens_1)
sig2 = lsh.compute_signature(abstracted_tokens_2)

is_candidate = lsh.are_candidates(sig1, sig2)
```

#### C. Extracting ML Features
```python
from ml.features import extract_toma_features

# Extracts 6D vector: Levenshtein Dist, Ratio, Jaro-Winkler, Jaro Sim, Dice, Jaccard
features = extract_toma_features(abstracted_tokens_1, abstracted_tokens_2)
```

### Step 4: Running the Test Suite
To verify the structural integrity of the codebase:
```bash
poetry run pytest
```
