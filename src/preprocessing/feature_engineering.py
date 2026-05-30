import pandas as pd
import numpy as np
import os

class FeatureEngineer:
    def __init__(self):
        pass
    
    def load_news_sentiment(self):
        """Load and aggregate news sentiment by month"""
        print("Loading news sentiment...")
        df = pd.read_csv('data/processed/news_sentiment.csv')
        df['date'] = pd.to_datetime(df['date'])
        df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()
        
        monthly = df.groupby('month').agg({
            'climate_anxiety_index': ['mean', 'std', 'max'],
            'urgency_score': ['mean', 'max'],
            'sentiment_score': 'mean'
        }).reset_index()
        
        # Flatten column names
        monthly.columns = ['month'] + ['_'.join(col).strip() for col in monthly.columns[1:]]
        print(f"  {len(monthly)} months, columns: {list(monthly.columns)}")
        return monthly
    
    def load_trends(self):
        """Load Google Trends data"""
        print("\nLoading Google Trends...")
        all_trends = {}
        
        files = {
            'preparedness': 'data/raw/trends_preparedness.csv',
            'homesteading': 'data/raw/trends_homesteading.csv',
            'migration': 'data/raw/trends_migration.csv',
            'anxiety': 'data/raw/trends_anxiety.csv',
            'water': 'data/raw/trends_water.csv',
            'energy': 'data/raw/trends_energy.csv'
        }
        
        for name, path in files.items():
            if not os.path.exists(path):
                continue
                
            df = pd.read_csv(path)
            df['date'] = pd.to_datetime(df['date'])
            df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()
            
            # Average by month
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            monthly = df.groupby('month')[numeric_cols].mean().reset_index()
            
            # Rename columns
            for col in numeric_cols:
                monthly = monthly.rename(columns={col: f'trend_{name}_{col}'})
            
            all_trends[name] = monthly
            print(f"  {name}: {len(monthly)} months")
        
        return all_trends
    
    def load_commodities(self):
        """Load commodity price data"""
        print("\nLoading commodities...")
        all_commodities = {}
        
        files = {
            'lithium': 'data/raw/commodity_lithium.csv',
            'water': 'data/raw/commodity_water.csv',
            'agriculture': 'data/raw/commodity_agriculture.csv',
            'clean_energy': 'data/raw/commodity_clean_energy.csv',
            'gold': 'data/raw/commodity_gold.csv',
            'solar': 'data/raw/commodity_solar.csv',
            'uranium': 'data/raw/commodity_uranium.csv'
        }
        
        for name, path in files.items():
            if not os.path.exists(path):
                continue
                
            df = pd.read_csv(path)
            
            # Find date column
            date_col = None
            for col in df.columns:
                if 'date' in col.lower():
                    date_col = col
                    break
            
            if date_col is None:
                # Check if date is the index
                df = df.reset_index()
                for col in df.columns:
                    if 'date' in col.lower():
                        date_col = col
                        break
            
            if date_col is None:
                print(f"  {name}: No date column found, skipping")
                continue
            
            df[date_col] = pd.to_datetime(df[date_col])
            df['month'] = df[date_col].dt.to_period('M').dt.to_timestamp()
            
            # Find price column (Close, close, or first numeric)
            price_col = None
            for col in ['Close', 'close', 'Adj Close', 'adj close']:
                if col in df.columns:
                    price_col = col
                    break
            
            if price_col is None:
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    price_col = numeric_cols[0]
            
            if price_col is None:
                print(f"  {name}: No price column found, skipping")
                continue
            
            monthly = df.groupby('month')[price_col].mean().reset_index()
            monthly = monthly.rename(columns={price_col: f'{name}_price'})
            
            all_commodities[name] = monthly
            print(f"  {name}: {len(monthly)} months, price col: {price_col}")
        
        return all_commodities
    
    def build_features(self):
        """Combine all data sources"""
        print("=" * 50)
        print("FEATURE ENGINEERING")
        print("=" * 50)
        
        # Load everything
        news = self.load_news_sentiment()
        trends = self.load_trends()
        commodities = self.load_commodities()
        
        # Start with news sentiment
        features = news.copy()
        print(f"\nBase features: {len(features)} rows")
        
        # Merge trends
        for name, df in trends.items():
            features = features.merge(df, on='month', how='outer')
            print(f"After merging trend_{name}: {len(features)} rows")
        
        # Merge commodities
        for name, df in commodities.items():
            features = features.merge(df, on='month', how='outer')
            print(f"After merging {name}_price: {len(features)} rows")
        
        # Sort and fill missing
        features = features.sort_values('month').reset_index(drop=True)
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features[numeric_cols] = features[numeric_cols].ffill().bfill()
        
        print(f"\nCombined: {len(features)} rows, {len(features.columns)} columns")
        
        # Create lag features
        print("\nCreating lag features...")
        feature_cols = [c for c in features.columns if c != 'month' and 'price' not in c]
        
        for col in feature_cols:
            for lag in [1, 2, 3]:
                features[f'{col}_lag_{lag}m'] = features[col].shift(lag)
        
        # Create targets (future price returns)
        print("Creating targets...")
        price_cols = [c for c in features.columns if '_price' in c and 'lag' not in c and 'future' not in c]
        
        for col in price_cols:
            features[f'{col}_future_3m'] = features[col].shift(-3) / features[col] - 1
        
        # Drop rows with no targets
        target_cols = [c for c in features.columns if '_future_' in c]
        features = features.dropna(subset=target_cols, how='all')
        
        print(f"\nFinal: {len(features)} rows, {len(features.columns)} columns")
        
        # Save
        os.makedirs('data/features', exist_ok=True)
        features.to_csv('data/features/model_ready.csv', index=False)
        print(f"\nSaved to data/features/model_ready.csv")
        
        return features


if __name__ == "__main__":
    engineer = FeatureEngineer()
    df = engineer.build_features()
    
    print(f"\n{'=' * 50}")
    print(f"Shape: {df.shape}")
    print(f"\nColumns ({len(df.columns)}):")
    for col in df.columns:
        print(f"  {col}")