#!/usr/bin/env python3
"""
JCCD-X: Unified Research Pipeline Entry Point.
Orchestrates the 10-stage process from Candidate Generation to Paper Metrics.
"""

import argparse
import logging
import os
import sys
from datetime import datetime

# Ensure JCCD-X is in the python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from jccdx.utils.config import ExperimentConfig
from jccdx.utils.logging import setup_logger, log_section
from jccdx.experiments.full_pipeline import FullPipelineExperiment
from jccdx.experiments.model_comparison import ModelComparisonExperiment

def main():
    parser = argparse.ArgumentParser(description="JCCD-X Experimental Pipeline")
    
    parser.add_argument(
        "--experiment",
        type=str,
        default="full",
        choices=["full", "model_comparison", "ablation"],
        help="Type of experiment to run (default: full)"
    )
    
    parser.add_argument(
        "--sample",
        type=int,
        help="Number of fragments to sample for quick runs"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Base directory for all outputs"
    )

    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (default: 0.5, try 0.8 for high precision)"
    )
    parser.add_argument(
        "--pos_weight",
        type=float,
        default=1.0,
        help="Multiplier for scale_pos_weight (default: 1.0)"
    )
    parser.add_argument(
        "--exclude_groups",
        type=str,
        nargs="+",
        help="Feature groups to exclude (e.g., token string)"
    )

    args = parser.parse_args()

    # 1. Setup timestamped output sub-folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    
    # 2. Initialize Config
    config = ExperimentConfig.from_args(args)
    config.output_dir = run_dir
    config.ensure_output_dirs()

    # 3. Setup Logger
    logger = setup_logger("jccdx", run_dir)
    log_section(logger, f"JCCD-X PIPELINE START: {args.experiment.upper()}")
    logger.info(f"Config: {config}")

    # 4. Dispatch Experiment
    try:
        if args.experiment == "full":
            exp = FullPipelineExperiment(config, logger)
            exp.run()
        elif args.experiment == "model_comparison":
            from jccdx.experiments.full_pipeline import FullPipelineExperiment as FPE
            # For model comparison, we still need basic data loading
            import pandas as pd
            df = pd.read_csv(config.train_dataset)
            if config.sample_size:
                df = df.sample(n=min(config.sample_size, len(df)), random_state=config.random_state)
            
            mc_exp = ModelComparisonExperiment(config, logger)
            mc_exp.run(df)
        elif args.experiment == "ablation":
            from jccdx.experiments.ablation import AblationRunner
            import pandas as pd
            df = pd.read_csv(config.train_dataset)
            runner = AblationRunner(config, logger)
            runner.run_all(df)
            
        log_section(logger, "PIPELINE COMPLETED")
        
    except Exception as e:
        logger.exception(f"Pipeline failed with error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
