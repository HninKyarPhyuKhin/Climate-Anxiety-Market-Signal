import pandas as pd
import sys
import os

# Add src to path so we can import sentiment_analysis
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from sentiment_analysis import ClimateSentimentAnalyzer

def analyze_news_articles():
    print("Loading news articles...")
    df = pd.read_csv('data/raw/news_articles.csv')
    
    print(f"Analyzing {len(df)} articles...")
    analyzer = ClimateSentimentAnalyzer()
    
    results = []
    for idx, row in df.iterrows():
        if idx % 10 == 0:
            print(f"  {idx}/{len(df)}...")
        
        text = f"{row['title']} {row.get('text', '')}"
        result = analyzer.analyze_sentiment(text)
        
        results.append({
            'id': row['id'],
            'date': row['created_utc'],
            'title': row['title'],
            'source': row['source'],
            'climate_anxiety_index': result['climate_anxiety_index'],
            'urgency_score': result['urgency_score'],
            'sentiment_score': result['sentiment_score']
        })
    
    result_df = pd.DataFrame(results)
    result_df.to_csv('data/processed/news_sentiment.csv', index=False)
    print(f"\nSaved to data/processed/news_sentiment.csv")
    
    return result_df

if __name__ == "__main__":
    df = analyze_news_articles()
    print(f"\nDataset shape: {df.shape}")
    print(df.head())