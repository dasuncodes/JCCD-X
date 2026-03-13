import matplotlib.pyplot.subplots
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_curve, auc, precision_recall_curve

class SystemVisualizer:
    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        # Apply standard aesthetic for papers
        sns.set_theme(style="whitegrid", palette="muted")
        
    def plot_confusion_matrix(self, cm: list[list[int]], filename="confusion_matrix.png"):
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Non-Clone', 'Clone'],
                    yticklabels=['Non-Clone', 'Clone'])
        plt.title('Classification Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()

    def plot_roc_curve(self, y_true: list[int], y_prob: list[float], filename="roc_curve.png"):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(7, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()
        
    def plot_precision_recall_curve(self, y_true: list[int], y_prob: list[float], filename="pr_curve.png"):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        
        plt.figure(figsize=(7, 6))
        plt.plot(recall, precision, color='purple', lw=2, label='PR Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()

    def plot_feature_importance(self, feature_names: list[str], importances: list[float], filename="feature_importance.png"):
        df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        
        plt.figure(figsize=(8, 6))
        sns.barplot(x='Importance', y='Feature', data=df, palette='viridis')
        plt.title('XGBoost Feature Importance')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()
        
    def plot_ablation_comparison(self, ablation_results: dict, metric="F1-Score", filename="ablation_f1.png"):
        """
        ablation_results: { 'Baseline': 0.90, 'No CST': 0.85, ... }
        """
        df = pd.DataFrame(list(ablation_results.items()), columns=['Configuration', metric])
        
        plt.figure(figsize=(9, 5))
        ax = sns.barplot(x='Configuration', y=metric, data=df, palette='Set2')
        plt.title(f'Ablation Study: {metric} Comparison')
        plt.ylim([0.0, 1.0])
        for i, p in enumerate(ax.patches):
            ax.annotate(f'{p.get_height():.3f}', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()
        
    def plot_scalability(self, sizes: list[int], times: list[float], filename="scalability.png"):
        plt.figure(figsize=(7, 5))
        plt.plot(sizes, times, marker='o', linestyle='-', color='indigo')
        plt.xlabel('Dataset Size (Pairs)')
        plt.ylabel('Execution Time (Seconds)')
        plt.title('Framework Scalability')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()
        
    def plot_kill_rates(self, kill_rates: dict, filename="kill_rates.png"):
        """
        kill_rates: {'mCW_A': 0.99, 'mSRI': 0.95, 'mDLs': 0.82, 'mSR': 0.78}
        """
        df = pd.DataFrame(list(kill_rates.items()), columns=['Mutation Type', 'Kill Rate'])
        
        plt.figure(figsize=(8, 5))
        ax = sns.barplot(x='Mutation Type', y='Kill Rate', data=df, palette='magma')
        plt.title('Robustness: Kill Rate by Mutation Type')
        plt.ylim([0.0, 1.05])
        plt.ylabel('Detection Rate (Kill Rate)')
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.2%}', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close()
