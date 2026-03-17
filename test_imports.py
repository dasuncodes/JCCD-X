import sys
import os

# Add src to python path
sys.path.append(os.path.join(os.getcwd(), "src"))

try:
    print("Testing imports...")
    from jccdx.utils.config import ExperimentConfig
    print("✓ jccdx.utils.config")
    from jccdx.utils.logging import setup_logger
    print("✓ jccdx.utils.logging")
    from jccdx.pipeline.normalization import normalize_source
    print("✓ jccdx.pipeline.normalization")
    from jccdx.pipeline.cst_parser import CSTParser
    print("✓ jccdx.pipeline.cst_parser")
    from jccdx.pipeline.token_abstraction import CodeTokenizer
    print("✓ jccdx.pipeline.token_abstraction")
    from jccdx.pipeline.shingling import generate_shingle_set
    print("✓ jccdx.pipeline.shingling")
    from jccdx.pipeline.minhash import MinHasher
    print("✓ jccdx.pipeline.minhash")
    from jccdx.pipeline.lsh import LSH
    print("✓ jccdx.pipeline.lsh")
    from jccdx.pipeline.candidate_generator import CandidateGenerator
    print("✓ jccdx.pipeline.candidate_generator")
    from jccdx.features.similarity_features import compute_similarity_features
    print("✓ jccdx.features.similarity_features")
    from jccdx.features.feature_groups import FEATURE_GROUPS
    print("✓ jccdx.features.feature_groups")
    from jccdx.models.model_registry import ModelRegistry
    print("✓ jccdx.models.model_registry")
    from jccdx.models.xgboost_classifier import XGBoostTuner
    print("✓ jccdx.models.xgboost_classifier")
    from jccdx.models.train_models import Trainer
    print("✓ jccdx.models.train_models")
    from jccdx.evaluation.metrics import compute_binary_metrics
    print("✓ jccdx.evaluation.metrics")
    from jccdx.evaluation.visualization import set_style
    print("✓ jccdx.evaluation.visualization")
    from jccdx.evaluation.runtime_metrics import RuntimeProfiler
    print("✓ jccdx.evaluation.runtime_metrics")
    from jccdx.experiments.full_pipeline import FullPipelineExperiment
    print("✓ jccdx.experiments.full_pipeline")
    from jccdx.experiments.ablation import AblationRunner
    print("✓ jccdx.experiments.ablation")
    from jccdx.experiments.model_comparison import ModelComparisonExperiment
    print("✓ jccdx.experiments.model_comparison")
    print("ALL IMPORTS SUCCESSFUL")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
