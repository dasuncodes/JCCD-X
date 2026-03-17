"""
Statistical Significance Testing
Performs paired t-test between models for comparison.
"""

from scipy.stats import ttest_rel

class StatisticalTest:
    def paired_ttest(self, scores_a, scores_b):
        t_stat, p_value = ttest_rel(scores_a, scores_b)
        return {'t_stat': t_stat, 'p_value': p_value}
