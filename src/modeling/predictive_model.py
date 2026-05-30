import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

class ClimateMarketPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.results = {}
    
    def load_data(self):
        """Load feature matrix"""
        df = pd.read_csv('data/features/model_ready.csv', parse_dates=['month'])
        print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        print(f"Date range: {df['month'].min()} to {df['month'].max()}")
        return df
    
    def prepare_data(self, df, target_col, test_size=0.2):
        """Prepare train/test split with time series awareness"""
        # Find target
        if target_col not in df.columns:
            print(f"Target {target_col} not found")
            return None, None, None, None, None
        
        # Exclude non-features
        exclude = ['month'] + [c for c in df.columns if 'future' in c]
        feature_cols = [c for c in df.columns if c not in exclude and c != target_col]
        
        # Remove rows with missing target
        mask = df[target_col].notna()
        df_clean = df[mask].copy()
        
        if len(df_clean) < 10:
            print(f"Not enough data for {target_col}: {len(df_clean)} rows")
            return None, None, None, None, None
        
        # Time-based split
        split_idx = int(len(df_clean) * (1 - test_size))
        
        train_df = df_clean.iloc[:split_idx]
        test_df = df_clean.iloc[split_idx:]
        
        X_train = train_df[feature_cols].fillna(0)
        y_train = train_df[target_col]
        X_test = test_df[feature_cols].fillna(0)
        y_test = test_df[target_col]
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers[target_col] = scaler
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols
    
    def train_model(self, df, target_col):
        """Train and evaluate models for one target"""
        print(f"\n{'='*50}")
        print(f"Training: {target_col}")
        print(f"{'='*50}")
        
        result = self.prepare_data(df, target_col)
        if result[0] is None:
            return None
        
        X_train, X_test, y_train, y_test, features = result
        
        print(f"Train: {len(X_train)}, Test: {len(X_test)}")
        print(f"Features: {len(features)}")
        
        # Try multiple models
        models = {
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1),
            'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=5),
            'Ridge': Ridge(alpha=1.0)
        }
        
        best_score = -np.inf
        best_model = None
        best_name = None
        
        for name, model in models.items():
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring='r2')
            
            # Train and test
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            test_r2 = r2_score(y_test, y_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"\n{name}:")
            print(f"  CV R²: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
            print(f"  Test R²: {test_r2:.3f}")
            print(f"  Test RMSE: {test_rmse:.4f}")
            
            if test_r2 > best_score:
                best_score = test_r2
                best_model = model
                best_name = name
        
        # Store best model
        self.models[target_col] = best_model
        
        # Feature importance
        if hasattr(best_model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': features,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            importance = pd.DataFrame({
                'feature': features,
                'importance': np.abs(best_model.coef_)
            }).sort_values('importance', ascending=False)
        
        print(f"\nBest model: {best_name} (R² = {best_score:.3f})")
        print(f"\nTop 5 features:")
        print(importance.head().to_string())
        
        self.results[target_col] = {
            'model': best_name,
            'r2': best_score,
            'features': features,
            'importance': importance
        }
        
        return best_model
    
    def run_all(self):
        """Train models for all commodity targets"""
        df = self.load_data()
        
        # Find all target columns
        target_cols = [c for c in df.columns if '_future_3m' in c]
        
        print(f"\nFound {len(target_cols)} targets:")
        for t in target_cols:
            print(f"  - {t}")
        
        for target in target_cols:
            self.train_model(df, target)
        
        # Save results
        os.makedirs('models', exist_ok=True)
        for target, model in self.models.items():
            joblib.dump(model, f"models/model_{target.replace('/', '_')}.pkl")
        
        # Summary
        print(f"\n{'='*50}")
        print("SUMMARY")
        print(f"{'='*50}")
        for target, result in self.results.items():
            print(f"{target}: {result['model']} (R² = {result['r2']:.3f})")
        
        return self.results


if __name__ == "__main__":
    predictor = ClimateMarketPredictor()
    results = predictor.run_all()