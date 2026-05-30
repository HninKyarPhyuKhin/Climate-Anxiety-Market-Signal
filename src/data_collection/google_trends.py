from pytrends.request import TrendReq
import pandas as pd
from datetime import datetime
import time

class GoogleTrendsCollector:
    def __init__(self):
        self.pytrends = TrendReq(hl='en-US', tz=360)
        
    def get_interest_over_time(self, keywords, timeframe='2019-01-01 2026-04-24'):
        """Fetch search interest for keywords"""
        print(f"Fetching: {keywords}")
        try:
            self.pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo='')
            data = self.pytrends.interest_over_time()
            
            if not data.empty:
                data = data.drop(columns=['isPartial'], errors='ignore')
            return data
        except Exception as e:
            print(f"Error: {e}")
            return pd.DataFrame()
    
    def collect_all(self):
        """Collect all keyword groups"""
        keyword_groups = {
            'preparedness': ['prepper', 'doomsday prep', 'survival gear', 'bug out bag'],
            'homesteading': ['homestead', 'off grid', 'solar panels', 'rainwater harvesting'],
            'migration': ['climate migration', 'move to canada', 'climate refugee', 'where to move climate'],
            'anxiety': ['climate anxiety', 'eco anxiety', 'climate grief', 'climate depression'],
            'water': ['water rights', 'water scarcity', 'drought', 'water filtration'],
            'energy': ['battery storage', 'home battery', 'lithium battery', 'backup power']
        }
        
        all_data = {}
        for category, keywords in keyword_groups.items():
            print(f"\n--- {category.upper()} ---")
            data = self.get_interest_over_time(keywords)
            
            if not data.empty:
                all_data[category] = data
                data.to_csv(f'data/raw/trends_{category}.csv')
                print(f"Saved {len(data)} rows")
            
            time.sleep(5)  # Rate limit - don't get blocked
            
        return all_data

if __name__ == "__main__":
    collector = GoogleTrendsCollector()
    data = collector.collect_all()
    print("\nDone. Check data/raw/ for CSV files.")