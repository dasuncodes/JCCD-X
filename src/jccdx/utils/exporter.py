"""
Export Utilities
Handles exporting metrics, tables, and results to CSV for paper.
"""

import pandas as pd
import os

class Exporter:
    def export_csv(self, data, filename, output_dir='outputs/metrics'):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, filename)
        df = pd.DataFrame(data)
        df.to_csv(path, index=False)
        print(f"Exported CSV to {path}")
