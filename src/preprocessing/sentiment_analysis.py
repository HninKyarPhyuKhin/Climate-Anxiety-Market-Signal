import pandas as pd
import numpy as np
from transformers import pipeline
import torch

class ClimateSentimentAnalyzer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        print("Loading sentiment model...")
        self.sentiment_pipe = pipeline(
            "sentiment-analysis", 
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=self.device
        )
        
        print("Loading emotion model...")
        self.emotion_pipe = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            device=self.device,
            return_all_scores=True
        )
        
        self.urgency_keywords = [
            'crisis', 'emergency', 'catastrophe', 'collapse', 'apocalypse',
            'urgent', 'now', 'immediate', 'running out', 'too late',
            'disaster', 'breakdown', 'tipping point', 'point of no return',
            'scared', 'terrified', 'anxious', 'doom', 'hopeless'
        ]
        
        self.action_keywords = [
            'prepper', 'homestead', 'off-grid', 'move', 'migrate',
            'stock up', 'buy land', 'solar', 'batteries', 'water storage'
        ]
        
    def calculate_urgency_score(self, text):
        text_lower = text.lower()
        urgency_count = sum(1 for word in self.urgency_keywords if word in text_lower)
        action_count = sum(1 for word in self.action_keywords if word in text_lower)
        
        exclamation_count = text.count('!')
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        
        urgency_score = (
            urgency_count * 2 + 
            action_count * 3 + 
            exclamation_count + 
            caps_ratio * 10
        )
        
        return min(urgency_score, 10)
    
    def analyze_sentiment(self, text):
        if pd.isna(text) or len(text) < 10:
            return {
                'sentiment_score': 0,
                'emotions': {},
                'urgency_score': 0,
                'climate_anxiety_index': 0
            }
        
        text = text[:512]
        
        sentiment_result = self.sentiment_pipe(text)[0]
        sentiment_score = sentiment_result['score'] if sentiment_result['label'] == 'NEGATIVE' else -sentiment_result['score']
        
        raw_emotions = self.emotion_pipe(text)[0]
        
        emotion_dict = {}
        if isinstance(raw_emotions, list) and len(raw_emotions) > 0:
            for item in raw_emotions:
                if isinstance(item, dict):
                    emotion_dict[item['label']] = item['score']
        elif isinstance(raw_emotions, dict):
            emotion_dict = raw_emotions
        
        urgency = self.calculate_urgency_score(text)
        
        fear_score = emotion_dict.get('fear', 0)
        sadness_score = emotion_dict.get('sadness', 0)
        negative_sentiment = sentiment_score if sentiment_score < 0 else 0
        climate_terms = 1 if any(word in text.lower() for word in ['climate', 'warming', 'carbon']) else 0
        
        anxiety_index = (
            fear_score * 0.3 +
            sadness_score * 0.2 +
            negative_sentiment * 0.2 +
            urgency * 0.1 +
            climate_terms * 0.2
        )
        
        return {
            'sentiment_score': sentiment_score,
            'emotions': emotion_dict,
            'urgency_score': urgency,
            'climate_anxiety_index': anxiety_index
        }


if __name__ == "__main__":
    test_posts = [
        "I'm terrified about climate change. Looking at land in Vermont and installing solar. Is it too late?",
        "Just bought 50 gallons of water storage and a backup generator. The drought news is getting worse.",
        "Feeling hopeless about the future. Everything feels pointless now."
    ]
    
    print("Loading models... (this takes 30-60 seconds the first time)\n")
    analyzer = ClimateSentimentAnalyzer()
    
    print("Testing sentiment analyzer:\n")
    for post in test_posts:
        result = analyzer.analyze_sentiment(post)
        print(f"Text: {post[:60]}...")
        print(f"  Anxiety Index: {result['climate_anxiety_index']:.3f}")
        print(f"  Urgency: {result['urgency_score']:.1f}")
        print()