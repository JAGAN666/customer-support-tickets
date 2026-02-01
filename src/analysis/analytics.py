"""
Analytics Module
Calculate KPIs and statistics for the dashboard.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


class TicketAnalytics:
    """Analytics engine for support ticket insights."""
    
    def __init__(self):
        self.df = None
        self.stats = None
    
    def load_data(self):
        """Load processed data for analytics."""
        all_data_path = PROCESSED_DIR / "all_data.csv"
        
        if all_data_path.exists():
            self.df = pd.read_csv(all_data_path)
            return True
        
        return False
    
    def get_overview_stats(self):
        """Get high-level overview statistics."""
        if self.df is None:
            self.load_data()
        
        if self.df is None:
            return {}
        
        return {
            'total_tickets': len(self.df),
            'priority_distribution': self.df['priority'].value_counts().to_dict(),
            'queue_distribution': self.df['queue'].value_counts().to_dict(),
            'type_distribution': self.df['type'].value_counts().to_dict(),
            'language_distribution': self.df['language'].value_counts().to_dict() if 'language' in self.df.columns else {},
        }
    
    def get_priority_stats(self):
        """Get priority-specific statistics."""
        if self.df is None:
            self.load_data()
        
        priority_counts = self.df['priority'].value_counts()
        total = len(self.df)
        
        return {
            priority: {
                'count': int(count),
                'percentage': round(count / total * 100, 1)
            }
            for priority, count in priority_counts.items()
        }
    
    def get_queue_stats(self):
        """Get department/queue statistics."""
        if self.df is None:
            self.load_data()
        
        queue_counts = self.df['queue'].value_counts()
        total = len(self.df)
        
        results = {
            queue: {
                'count': int(count),
                'percentage': round(count / total * 100, 1),
                'priority_breakdown': self.df[self.df['queue'] == queue]['priority'].value_counts().to_dict()
            }
            for queue, count in queue_counts.items()
        }
        
        return results
    
    def get_type_stats(self):
        """Get ticket type statistics."""
        if self.df is None:
            self.load_data()
        
        type_counts = self.df['type'].value_counts()
        total = len(self.df)
        
        return {
            ticket_type: {
                'count': int(count),
                'percentage': round(count / total * 100, 1)
            }
            for ticket_type, count in type_counts.items()
        }
    
    def get_text_stats(self):
        """Get text-related statistics."""
        if self.df is None:
            self.load_data()
        
        text_lengths = self.df['text'].fillna('').str.len()
        word_counts = self.df['text'].fillna('').str.split().str.len()
        
        return {
            'avg_text_length': round(text_lengths.mean(), 1),
            'max_text_length': int(text_lengths.max()),
            'min_text_length': int(text_lengths.min()),
            'avg_word_count': round(word_counts.mean(), 1),
            'max_word_count': int(word_counts.max()),
        }
    
    def get_top_keywords(self, n=20):
        """Extract top keywords from ticket text."""
        if self.df is None:
            self.load_data()
        
        # Common stopwords
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 
                    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                    'could', 'should', 'may', 'might', 'must', 'shall', 'can',
                    'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                    'as', 'into', 'through', 'during', 'before', 'after', 'above',
                    'below', 'between', 'under', 'over', 'out', 'up', 'down',
                    'and', 'or', 'but', 'if', 'then', 'than', 'so', 'that', 'this',
                    'these', 'those', 'it', 'its', 'i', 'me', 'my', 'we', 'our',
                    'you', 'your', 'he', 'she', 'they', 'them', 'his', 'her', 'their',
                    'not', 'no', 'yes', 'all', 'any', 'some', 'just', 'only', 'also'}
        
        all_text = ' '.join(self.df['text'].fillna('').str.lower())
        words = all_text.split()
        words = [w for w in words if len(w) > 2 and w not in stopwords and w.isalpha()]
        
        word_counts = Counter(words)
        return dict(word_counts.most_common(n))
    
    def get_satisfaction_stats(self):
        """Get customer satisfaction statistics (if available)."""
        if self.df is None:
            self.load_data()
        
        if 'satisfaction' not in self.df.columns:
            return None
        
        sat_data = self.df['satisfaction'].dropna()
        
        if len(sat_data) == 0:
            return None
        
        return {
            'average': round(sat_data.mean(), 2),
            'distribution': sat_data.value_counts().sort_index().to_dict(),
            'total_rated': int(len(sat_data))
        }
    
    def get_all_analytics(self):
        """Get comprehensive analytics for dashboard."""
        if self.df is None:
            if not self.load_data():
                return {'error': 'No data available'}
        
        return {
            'overview': self.get_overview_stats(),
            'priority': self.get_priority_stats(),
            'queue': self.get_queue_stats(),
            'type': self.get_type_stats(),
            'text': self.get_text_stats(),
            'keywords': self.get_top_keywords(),
            'satisfaction': self.get_satisfaction_stats(),
            'generated_at': datetime.now().isoformat()
        }
    
    def save_analytics(self):
        """Save analytics to JSON for static serving."""
        analytics = self.get_all_analytics()
        
        output_path = PROCESSED_DIR / "analytics.json"
        with open(output_path, 'w') as f:
            json.dump(analytics, f, indent=2)
        
        print(f"💾 Analytics saved to {output_path}")
        
        return analytics


def main():
    """Generate and save analytics."""
    print("📊 Generating Ticket Analytics")
    print("=" * 50)
    
    analytics = TicketAnalytics()
    
    if not analytics.load_data():
        print("❌ No processed data found. Run preprocess.py first.")
        return
    
    results = analytics.save_analytics()
    
    print(f"\n📈 Overview:")
    print(f"   Total Tickets: {results['overview']['total_tickets']}")
    print(f"\n   Priority Distribution:")
    for priority, data in results['priority'].items():
        print(f"      {priority}: {data['count']} ({data['percentage']}%)")
    
    print(f"\n   Top 10 Keywords:")
    for word, count in list(results['keywords'].items())[:10]:
        print(f"      {word}: {count}")


if __name__ == "__main__":
    main()
