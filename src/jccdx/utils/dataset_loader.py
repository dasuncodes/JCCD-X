"""
Dataset Loader
Handles loading and preprocessing of datasets for pipeline stages.
"""

import pandas as pd

class DatasetLoader:
    def load(self, dataset_name):
        if dataset_name == 'type3_vs_other':
            path = 'data/processed/type3_vs_others.csv'
        elif dataset_name == 'full_dataset':
            path = 'data/processed/full_dataset.csv'
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        df = pd.read_csv(path)
        # [TODO] Additional preprocessing if needed
        return df
