"""
Sentiment Analysis Module
Analyze sentiment of support tickets.
"""

import json
from pathlib import Path
import pandas as pd
import re
from collections import Counter

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


class SentimentAnalyzer:
    """Simple sentiment analyzer for support tickets."""
    
    def __init__(self):
        # Define sentiment lexicons
        self.positive_words = {
            'thank', 'thanks', 'great', 'good', 'excellent', 'awesome', 'amazing',
            'wonderful', 'fantastic', 'perfect', 'love', 'helpful', 'happy',
            'pleased', 'satisfied', 'appreciate', 'best', 'nice', 'working',
            'solved', 'resolved', 'fixed', 'success', 'successful'
        }
        
        self.negative_words = {
            'error', 'problem', 'issue', 'fail', 'failed', 'failure', 'broken',
            'crash', 'crashed', 'bug', 'wrong', 'bad', 'terrible', 'awful',
            'horrible', 'worst', 'hate', 'angry', 'frustrated', 'annoying',
            'disappointed', 'useless', 'stuck', 'cannot', 'unable', 'urgent',
            'critical', 'emergency', 'asap', 'immediately', 'not working',
            'doesnt work', 'doesn\'t work', 'help', 'please help'
        }
        
        self.intensifiers = {'very', 'really', 'extremely', 'absolutely', 'totally'}
        self.negators = {'not', 'no', 'never', 'none', 'nothing', 'neither'}
    
    def analyze(self, text):
        """Analyze sentiment of a single text."""
        if not text or pd.isna(text):
            return {'score': 0, 'label': 'neutral', 'confidence': 0.5}
        
        text = str(text).lower()
        words = re.findall(r'\b\w+\b', text)
        
        positive_count = sum(1 for w in words if w in self.positive_words)
        negative_count = sum(1 for w in words if w in self.negative_words)
        
        # Check for negation (simple approach)
        for i, word in enumerate(words):
            if word in self.negators and i + 1 < len(words):
                next_word = words[i + 1]
                if next_word in self.positive_words:
                    positive_count -= 1
                    negative_count += 1
                elif next_word in self.negative_words:
                    negative_count -= 1
                    positive_count += 1
        
        # Check for intensifiers
        intensifier_count = sum(1 for w in words if w in self.intensifiers)
        
        # Calculate score (-1 to 1)
        total = positive_count + negative_count
        if total == 0:
            score = 0
        else:
            score = (positive_count - negative_count) / total
            score *= (1 + 0.1 * intensifier_count)  # Boost with intensifiers
            score = max(-1, min(1, score))  # Clamp
        
        # Determine label
        if score > 0.2:
            label = 'positive'
        elif score < -0.2:
            label = 'negative'
        else:
            label = 'neutral'
        
        # Confidence based on word count
        confidence = min(1.0, 0.5 + 0.1 * total)
        
        return {
            'score': round(score, 3),
            'label': label,
            'confidence': round(confidence, 3),
            'positive_words': positive_count,
            'negative_words': negative_count
        }
    
    def analyze_batch(self, texts):
        """Analyze sentiment for multiple texts."""
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results
    
    def get_aggregate_stats(self, sentiments):
        """Get aggregate sentiment statistics."""
        labels = [s['label'] for s in sentiments]
        scores = [s['score'] for s in sentiments]
        
        label_counts = Counter(labels)
        
        return {
            'distribution': dict(label_counts),
            'percentages': {
                k: round(v / len(labels) * 100, 1) 
                for k, v in label_counts.items()
            },
            'average_score': round(sum(scores) / len(scores), 3) if scores else 0,
            'total_analyzed': len(sentiments)
        }


def analyze_dataset():
    """Analyze sentiment for the entire dataset."""
    print("😊 Sentiment Analysis")
    print("=" * 50)
    
    # Load data
    data_path = PROCESSED_DIR / "all_data.csv"
    if not data_path.exists():
        print("❌ No processed data found. Run preprocess.py first.")
        return
    
    df = pd.read_csv(data_path)
    print(f"📂 Loaded {len(df)} records")
    
    # Analyze sentiment
    analyzer = SentimentAnalyzer()
    print("\n🔍 Analyzing sentiment...")
    
    sentiments = analyzer.analyze_batch(df['text'].fillna(''))
    
    # Add to DataFrame
    df['sentiment_score'] = [s['score'] for s in sentiments]
    df['sentiment_label'] = [s['label'] for s in sentiments]
    
    # Get stats
    stats = analyzer.get_aggregate_stats(sentiments)
    
    print(f"\n📊 Sentiment Distribution:")
    for label, pct in stats['percentages'].items():
        emoji = '😊' if label == 'positive' else ('😐' if label == 'neutral' else '😞')
        print(f"   {emoji} {label}: {pct}%")
    
    print(f"\n   Average Score: {stats['average_score']}")
    
    # Analyze sentiment by priority
    print("\n📈 Sentiment by Priority:")
    for priority in df['priority'].unique():
        priority_df = df[df['priority'] == priority]
        avg_score = priority_df['sentiment_score'].mean()
        print(f"   {priority}: {avg_score:.3f}")
    
    # Save results
    df.to_csv(PROCESSED_DIR / "all_data_with_sentiment.csv", index=False)
    
    sentiment_stats = {
        'overall': stats,
        'by_priority': {
            priority: {
                'average_score': round(df[df['priority'] == priority]['sentiment_score'].mean(), 3),
                'count': int(len(df[df['priority'] == priority]))
            }
            for priority in df['priority'].unique()
        }
    }
    
    with open(PROCESSED_DIR / "sentiment_stats.json", 'w') as f:
        json.dump(sentiment_stats, f, indent=2)
    
    print(f"\n💾 Saved sentiment analysis results")
    
    return stats


if __name__ == "__main__":
    analyze_dataset()
