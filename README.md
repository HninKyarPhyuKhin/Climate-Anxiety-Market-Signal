# Climate Anxiery as Predictive Market Signal

A data analyst project that analyzes climate anxiety discourse to predict commodity price movements.

## What it does

- Scrape climate-related news articles via NewsAPI
- Analyzes sentiment using RoBERTa transformer models 
- Tracks Google Trends for prepper/homesteading/mogration terms
- Fetches commodity prices (water, lithium, agriculture, clean energy) from Yahoo Finance
- Builds predictive models using Gradient Boosting and Random Forest
- Visualizes everything in an interactive Dash dashboard

## Tech Stack

- **Python** - pandas, numpy, scikit-learn
- **NLP** - Hugging Face Transformers (RoBERTa for sentiment, DistilRoBERTa for emotions)
- **Data Collection** - NewsAPI, Google Trends (pytrends), Yahoo Finance (yfinance)
- **Visualization** - Plotly Dash
- **ML** - GradientBoostingRegressor, RandomForestRegressor, Ridge regression

## Pipeline

1. `src/data_collection/news_scraper.py` — Fetch climate news
2. `src/data_collection/google_trends.py` — Fetch search trends
3. `src/data_collection/commodity_data.py` — Fetch commodity prices
4. `src/preprocessing/sentiment_analysis.py` — NLP sentiment scoring
5. `src/preprocessing/feature_engineering.py` — Build feature matrix
6. `src/modeling/predictive_model.py` — Train predictive models
7. `src/visualization/dashboard.py` — Interactive dashboard

## How to run
```bash
# Install dependencies
pip install -r requirements.txt

# Collect data
python src/data_collection/news_scraper.py
python src/data_collection/google_trends.py
python src/data_collection/commodity_data.py

# Process
python src/preprocessing/sentiment_analysis.py
python src/preprocessing/feature_engineering.py

# Model
python src/modeling/predictive_model.py

# Dashboard
python src/visualization/dashboard.py

Key Results
- Built a "Climate Anxiety Index" combining sentiment, emotion detection, and urgency scoring
- Water commodities showed weak positive correlation (R² = 0.133) with anxiety signals
- Google Trends for "homesteading" and "off-grid" emerged as top predictive features
- Model performance limited by 30-day news window; Reddit API integration would extend to 2+ years

Limitations & Future Work

- NewsAPI free tier limited to 30 days of historical data
- Reddit API approval pending for longer-term discourse analysis
- Model accuracy would improve significantly with 2+ years of training data
- Future: Integrate UNHCR displacement data, Twitter/X API, options market implied volatility