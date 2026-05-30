import yfinance as yf
import pandas as pd

class CommodityDataCollector:
    def __init__(self):
        self.tickers = {
            'lithium': 'LIT',
            'water': 'CGW',
            'agriculture': 'DBA',
            'clean_energy': 'ICLN',
            'solar': 'TAN',
            'gold': 'GC=F',
            'silver': 'SI=F',
            'uranium': 'URA'
        }
        
    def fetch_all(self, period='5y'):
        all_data = {}
        
        for name, ticker in self.tickers.items():
            print(f"Fetching {name} ({ticker})...")
            try:
                data = yf.download(ticker, period=period, interval='1mo', progress=False)
                if not data.empty:
                    # Reset index to make Date a column
                    data = data.reset_index()
                    # Flatten multi-level columns if they exist
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = [' '.join(col).strip() if col[1] not in ['nan', 'NaN'] else col[0] for col in data.columns.values]
                    data.to_csv(f'data/raw/commodity_{name}.csv', index=False)
                    all_data[name] = data
                    print(f"  Saved {len(data)} months, columns: {list(data.columns)}")
            except Exception as e:
                print(f"  Failed: {e}")
                
        return all_data

if __name__ == "__main__":
    collector = CommodityDataCollector()
    data = collector.fetch_all()
    print("\nDone.")