import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
# Assuming lightgbm and catboost available, otherwise omitted
# import lightgbm as lgb
# from catboost import CatBoostClassifier

class CloneClassifier:
    def __init__(self, tree_depth=32, use_ensemble=False):
        """
        Initializes the model. 
        Param tree_depth is configurable for ablations. Default 32 as per paper.
        """
        self.use_ensemble = use_ensemble
        self.tree_depth = tree_depth
        
        # Base XGBoost model
        self.xgb_model = xgb.XGBClassifier(
            max_depth=self.tree_depth,
            learning_rate=0.1,
            n_estimators=100,
            objective='binary:logistic',
            eval_metric=['logloss', 'error'],
            use_label_encoder=False
        )
        
        self.ensemble_model = None
        if use_ensemble:
            try:
                from sklearn.ensemble import StackingClassifier
                import lightgbm as lgb
                from catboost import CatBoostClassifier
                
                estimators = [
                    ('xgb', self.xgb_model),
                    ('lgb', lgb.LGBMClassifier(max_depth=self.tree_depth, learning_rate=0.1)),
                    ('cat', CatBoostClassifier(depth=min(16, self.tree_depth), iterations=100, verbose=0)) # catboost limits depth to 16
                ]
                self.ensemble_model = StackingClassifier(
                    estimators=estimators, 
                    final_estimator=RandomForestClassifier(n_estimators=50)
                )
            except ImportError:
                print("Ensemble libraries not installed. Falling back to XGBoost.")
                self.use_ensemble = False
                
    def train(self, X: list[list[float]], y: list[int]):
        """
        Trains the selected model on the 6D feature arrays.
        """
        model = self.ensemble_model if self.use_ensemble else self.xgb_model
        model.fit(X, y)
        
    def predict(self, X: list[list[float]]) -> list[int]:
        """
        Predicts binary classes for input feature arrays.
        """
        model = self.ensemble_model if self.use_ensemble else self.xgb_model
        return model.predict(X)

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        """
        Returns prediction probabilities for the positive class (clone).
        """
        model = self.ensemble_model if self.use_ensemble else self.xgb_model
        out = model.predict_proba(X)
        return [p[1] for p in out]
