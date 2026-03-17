"""
Centralized experiment configuration for JCCD-X.
All pipeline parameters flow through ExperimentConfig.
"""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class ExperimentConfig:
    """Master configuration for all JCCD-X experiments."""

    # Reproducibility
    random_state: int = 42

    # Cross-validation
    n_folds: int = 5

    # MinHash / LSH parameters (Training)
    minhash_num_perm: int = 128
    lsh_bands: int = 20
    lsh_rows: int = 5

    # Dataset paths (relative to project root)
    train_dataset: str = os.path.join("data", "processed", "feature_vectors_enhanced.csv")
    eval_dataset: str = os.path.join("data", "processed", "full_dataset.csv")
    feature_dataset: str = os.path.join("data", "processed", "feature_vectors_enhanced.csv")

    # Output directories
    output_dir: str = "outputs"
    models_dir: str = os.path.join("outputs", "models")
    metrics_dir: str = os.path.join("outputs", "metrics")
    plots_dir: str = os.path.join("outputs", "plots")
    experiments_dir: str = os.path.join("outputs", "experiments")

    # Sample size for quick testing (None = use full dataset)
    sample_size: Optional[int] = None

    # XGBoost hyperparameter tuning
    xgb_n_iter: int = 20          # RandomizedSearch iterations
    xgb_cv_folds: int = 3         # Inner CV folds for tuning
    classification_threshold: float = 0.5  # Confidence threshold for positive class
    use_hard_filter: bool = False  # Enable rule-based post-filtering
    pos_weight_multiplier: float = 1.0  # Scalar to adjust scale_pos_weight
    excluded_feature_groups: list[str] = field(default_factory=list)

    # LSH calibrated parameters (Prediction)
    lsh_num_hashes: int = 128
    lsh_num_bands: int = 20
    lsh_rows_per_band: int = 5

    # Visualization
    fig_dpi: int = 300
    fig_format: str = "png"

    def ensure_output_dirs(self):
        """Create all output directories if they don't exist."""
        for d in [self.output_dir, self.models_dir, self.metrics_dir,
                  self.plots_dir, self.experiments_dir]:
            os.makedirs(d, exist_ok=True)

    @classmethod
    def from_args(cls, args) -> "ExperimentConfig":
        """Build config from parsed CLI args."""
        cfg = cls()
        if hasattr(args, "sample") and args.sample:
            cfg.sample_size = args.sample
        if hasattr(args, "output_dir") and args.output_dir:
            cfg.output_dir = args.output_dir
            cfg.models_dir = os.path.join(args.output_dir, "models")
            cfg.metrics_dir = os.path.join(args.output_dir, "metrics")
            cfg.plots_dir = os.path.join(args.output_dir, "plots")
            cfg.experiments_dir = os.path.join(args.output_dir, "experiments")
        if hasattr(args, "random_state") and args.random_state:
            cfg.random_state = args.random_state
        if hasattr(args, "threshold") and args.threshold:
            cfg.classification_threshold = args.threshold
        if hasattr(args, "pos_weight") and args.pos_weight:
            cfg.pos_weight_multiplier = args.pos_weight
        if hasattr(args, "exclude_groups") and args.exclude_groups:
            cfg.excluded_feature_groups = args.exclude_groups
        return cfg
