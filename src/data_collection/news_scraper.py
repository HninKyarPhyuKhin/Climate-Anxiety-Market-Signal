import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import os
from dotenv import load_dotenv

load_dotenv()

class NewsScraper:
    def __init__(self):
        self.api_key = os.getenv('NEWSAPI_KEY', '').strip().strip('"').strip("'")
        print(f"API Key loaded: {'Yes' if self.api_key else 'No'}")
        print(f"Key length: {len(self.api_key)}")
        
    def fetch_from_newsapi(self, queries=None, days_back=30):
        """Fetch articles from NewsAPI"""
        
        if not self.api_key:
            print("ERROR: No API key found in .env file")
            print("Make sure .env contains: NEWSAPI_KEY=your_key_here")
            return pd.DataFrame()
        
        if queries is None:
            queries = ['climate change', 'global warming', 'climate crisis', 
                      'extreme weather', 'carbon emissions']
        
        all_articles = []
        
        for query in queries:
            print(f"\nSearching: '{query}'...")
            
            url = "https://newsapi.org/v2/everything"
            params = {
                'q': query,
                'from': (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d'),
                'language': 'en',
                'sortBy': 'relevancy',
                'pageSize': 100,
                'page': 1,
                'apiKey': self.api_key
            }
            
            try:
                response = requests.get(url, params=params, timeout=30)
                data = response.json()
                
                if data.get('status') == 'error':
                    print(f"  API Error: {data.get('message', 'Unknown')}")
                    continue
                
                articles = data.get('articles', [])
                print(f"  Found {len(articles)} articles")
                
                for article in articles:
                    all_articles.append({
                        'id': article.get('url', '')[-20:].replace('/', '_'),
                        'title': article.get('title', ''),
                        'text': (article.get('description', '') or '')[:500],
                        'url': article.get('url', ''),
                        'source': article.get('source', {}).get('name', 'unknown'),
                        'subreddit': f"news_{article.get('source', {}).get('name', 'unknown').lower().replace(' ', '_')}",
                        'score': 0,
                        'num_comments': 0,
                        'created_utc': pd.to_datetime(article.get('publishedAt')) if article.get('publishedAt') else datetime.now()
                    })
                
                time.sleep(1)
                
            except Exception as e:
                print(f"  Error: {e}")
        
        # Remove duplicates
        seen = set()
        unique = []
        for a in all_articles:
            if a['url'] not in seen:
                seen.add(a['url'])
                unique.append(a)
        
        df = pd.DataFrame(unique)
        print(f"\nTotal unique articles: {len(df)}")
        return df
    
    def run(self, days_back=30):
        print("=" * 50)
        print("NEWS SCRAPER")
        print("=" * 50)
        
        df = self.fetch_from_newsapi(days_back=days_back)
        
        if df.empty:
            print("No articles found")
            return df
        
        df.to_csv('data/raw/news_articles.csv', index=False)
        print(f"\nSaved to data/raw/news_articles.csv")
        
        return df


if __name__ == "__main__":
    scraper = NewsScraper()
    df = scraper.run(days_back=25)
    
    if not df.empty:
        print(f"\nDataset shape: {df.shape}")
        print("\nSample titles:")
        for title in df['title'].head(5):
            print(f"  - {title[:80]}...")
    else:
        print("\nNo data to preview")