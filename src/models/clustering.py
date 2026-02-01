"""
Clustering Models
Discover patterns and group similar tickets using embeddings and clustering.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from collections import Counter
import joblib

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"


class TicketClusterer:
    """Cluster tickets to discover patterns and topics."""
    
    def __init__(self, n_clusters=8):
        self.n_clusters = n_clusters
        self.vectorizer = None
        self.kmeans = None
        self.pca = None
        self.cluster_labels = None
        self.cluster_keywords = None
    
    def load_data(self):
        """Load processed data for clustering."""
        print("📂 Loading data for clustering...")
        
        df = pd.read_csv(PROCESSED_DIR / "all_data.csv")
        print(f"   Loaded {len(df)} records")
        
        return df
    
    def create_embeddings(self, texts):
        """Create TF-IDF embeddings for clustering."""
        print("\n🔤 Creating text embeddings...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            min_df=2,
            max_df=0.9,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        
        embeddings = self.vectorizer.fit_transform(texts)
        print(f"   Embedding shape: {embeddings.shape}")
        
        return embeddings
    
    def find_optimal_clusters(self, X, max_clusters=15):
        """Find optimal number of clusters using silhouette score."""
        print("\n🔍 Finding optimal cluster count...")
        
        scores = []
        
        for k in range(2, min(max_clusters + 1, X.shape[0])):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            score = silhouette_score(X, labels)
            scores.append((k, score))
            print(f"   k={k}: silhouette={score:.4f}")
        
        best_k, best_score = max(scores, key=lambda x: x[1])
        print(f"   ✅ Optimal k={best_k} (score={best_score:.4f})")
        
        return best_k
    
    def cluster(self, X, texts, auto_k=True):
        """Perform K-means clustering."""
        print("\n🎯 Performing K-means clustering...")
        
        if auto_k and X.shape[0] > 50:
            self.n_clusters = self.find_optimal_clusters(X)
        
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10
        )
        
        self.cluster_labels = self.kmeans.fit_predict(X)
        
        # Calculate cluster statistics
        cluster_counts = Counter(self.cluster_labels)
        print(f"\n   Cluster distribution:")
        for cluster_id, count in sorted(cluster_counts.items()):
            print(f"   Cluster {cluster_id}: {count} tickets ({count/len(self.cluster_labels)*100:.1f}%)")
        
        return self.cluster_labels
    
    def extract_cluster_keywords(self, texts, top_n=5):
        """Extract top keywords for each cluster."""
        print("\n🔑 Extracting cluster keywords...")
        
        feature_names = self.vectorizer.get_feature_names_out()
        self.cluster_keywords = {}
        
        for cluster_id in range(self.n_clusters):
            # Get indices of texts in this cluster
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                self.cluster_keywords[cluster_id] = []
                continue
            
            # Get TF-IDF vectors for this cluster
            cluster_texts = [texts.iloc[i] for i in cluster_indices]
            cluster_tfidf = self.vectorizer.transform(cluster_texts)
            
            # Average TF-IDF scores
            avg_tfidf = np.asarray(cluster_tfidf.mean(axis=0)).flatten()
            
            # Get top keywords
            top_indices = avg_tfidf.argsort()[-top_n:][::-1]
            keywords = [feature_names[i] for i in top_indices]
            
            self.cluster_keywords[cluster_id] = keywords
            print(f"   Cluster {cluster_id}: {', '.join(keywords)}")
        
        return self.cluster_keywords
    
    def reduce_dimensions(self, X, method='pca'):
        """Reduce dimensions for visualization."""
        print(f"\n📉 Reducing dimensions using {method.upper()}...")
        
        X_dense = X.toarray() if hasattr(X, 'toarray') else X
        
        if method == 'pca':
            self.pca = PCA(n_components=2, random_state=42)
            X_2d = self.pca.fit_transform(X_dense)
        elif method == 'tsne':
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            X_2d = tsne.fit_transform(X_dense)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        print(f"   Reduced to shape: {X_2d.shape}")
        
        return X_2d
    
    def fit(self, df=None, auto_k=True):
        """Full clustering pipeline."""
        print("🎫 Ticket Clustering Pipeline")
        print("=" * 50)
        
        if df is None:
            df = self.load_data()
        
        texts = df['text'].fillna('')
        
        # Create embeddings
        X = self.create_embeddings(texts)
        
        # Cluster
        labels = self.cluster(X, texts, auto_k=auto_k)
        
        # Extract keywords
        keywords = self.extract_cluster_keywords(texts)
        
        # Reduce dimensions for visualization
        X_2d = self.reduce_dimensions(X, method='pca')
        
        # Create results DataFrame
        results = df.copy()
        results['cluster'] = labels
        results['x'] = X_2d[:, 0]
        results['y'] = X_2d[:, 1]
        
        return results, keywords
    
    def save(self):
        """Save clustering model and results."""
        print("\n💾 Saving clustering model...")
        
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.vectorizer, MODELS_DIR / "cluster_vectorizer.joblib")
        joblib.dump(self.kmeans, MODELS_DIR / "kmeans.joblib")
        
        if self.pca:
            joblib.dump(self.pca, MODELS_DIR / "pca.joblib")
        
        cluster_info = {
            'n_clusters': self.n_clusters,
            'keywords': {str(k): v for k, v in self.cluster_keywords.items()}
        }
        
        with open(MODELS_DIR / "cluster_info.json", 'w') as f:
            json.dump(cluster_info, f, indent=2)
        
        print(f"   Saved to {MODELS_DIR}")
    
    def load(self):
        """Load saved clustering model."""
        print("📂 Loading clustering model...")
        
        self.vectorizer = joblib.load(MODELS_DIR / "cluster_vectorizer.joblib")
        self.kmeans = joblib.load(MODELS_DIR / "kmeans.joblib")
        
        if (MODELS_DIR / "pca.joblib").exists():
            self.pca = joblib.load(MODELS_DIR / "pca.joblib")
        
        with open(MODELS_DIR / "cluster_info.json", 'r') as f:
            cluster_info = json.load(f)
        
        self.n_clusters = cluster_info['n_clusters']
        self.cluster_keywords = {int(k): v for k, v in cluster_info['keywords'].items()}
        
        print(f"   Loaded {self.n_clusters} clusters")
    
    def predict(self, text):
        """Predict cluster for new text."""
        if self.vectorizer is None or self.kmeans is None:
            self.load()
        
        X = self.vectorizer.transform([text])
        cluster = self.kmeans.predict(X)[0]
        
        # Get 2D position if PCA available
        if self.pca:
            X_2d = self.pca.transform(X.toarray())
            x, y = float(X_2d[0, 0]), float(X_2d[0, 1])
        else:
            x, y = 0.0, 0.0
        
        return {
            'cluster': int(cluster),
            'keywords': self.cluster_keywords.get(cluster, []),
            'position': {'x': x, 'y': y}
        }


def main():
    """Run clustering pipeline."""
    clusterer = TicketClusterer(n_clusters=8)
    
    try:
        results, keywords = clusterer.fit(auto_k=True)
        clusterer.save()
        
        # Save visualization data
        viz_data = results[['text', 'priority', 'queue', 'cluster', 'x', 'y']].head(1000)
        viz_data.to_csv(PROCESSED_DIR / "cluster_viz_data.csv", index=False)
        
        print("\n" + "=" * 50)
        print("✨ Clustering complete!")
        
        # Demo prediction
        demo_texts = [
            "Cannot connect to the server. Network timeout error.",
            "I want a refund for my purchase",
            "How do I reset my password?",
        ]
        
        print("\n🎯 Demo Cluster Predictions:")
        for text in demo_texts:
            pred = clusterer.predict(text)
            print(f"\n   '{text[:40]}...'")
            print(f"   → Cluster {pred['cluster']}: {', '.join(pred['keywords'][:3])}")
        
    except FileNotFoundError:
        print("❌ Processed data not found. Run preprocess.py first.")


if __name__ == "__main__":
    main()
