"""
Data Preprocessing Script
Cleans and prepares the datasets for ML model training.
"""

import os
import re
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


class TextPreprocessor:
    """Text preprocessing utilities."""
    
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
    
    def clean_text(self, text):
        """Clean and normalize text."""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s.,!?]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text):
        """Remove stopwords from text."""
        try:
            tokens = word_tokenize(text)
            tokens = [t for t in tokens if t not in self.stop_words]
            return ' '.join(tokens)
        except:
            return text


def load_raw_data():
    """Load all available raw datasets."""
    datasets = {}
    
    # Load Hugging Face dataset
    hf_path = RAW_DIR / "huggingface_tickets.csv"
    if hf_path.exists():
        print(f"📂 Loading Hugging Face dataset from {hf_path}")
        datasets['huggingface'] = pd.read_csv(hf_path)
        print(f"   Loaded {len(datasets['huggingface'])} records")
    
    # Load Kaggle dataset
    kaggle_path = RAW_DIR / "kaggle_tickets.csv"
    if kaggle_path.exists():
        print(f"📂 Loading Kaggle dataset from {kaggle_path}")
        datasets['kaggle'] = pd.read_csv(kaggle_path)
        print(f"   Loaded {len(datasets['kaggle'])} records")
    
    # Load sample dataset as fallback
    sample_path = RAW_DIR / "sample_tickets.csv"
    if sample_path.exists() and len(datasets) == 0:
        print(f"📂 Loading sample dataset from {sample_path}")
        datasets['sample'] = pd.read_csv(sample_path)
        print(f"   Loaded {len(datasets['sample'])} records")
    
    return datasets


def preprocess_huggingface(df):
    """Preprocess the Hugging Face dataset."""
    print("\n🔧 Preprocessing Hugging Face dataset...")
    
    preprocessor = TextPreprocessor()
    
    # Standardize column names
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    
    # Get text column (could be 'text', 'body', 'content', etc.)
    text_col = None
    for col in ['text', 'body', 'content', 'email', 'message', 'subject']:
        if col in df.columns:
            text_col = col
            break
    
    if text_col is None:
        # Use first string column
        for col in df.columns:
            if df[col].dtype == 'object':
                text_col = col
                break
    
    if text_col:
        print(f"   Using '{text_col}' as text column")
        df['processed_text'] = df[text_col].apply(preprocessor.clean_text)
    
    # Standardize priority labels
    if 'priority' in df.columns:
        priority_map = {
            '1': 'Low', 'low': 'Low', 'Low': 'Low', 1: 'Low',
            '2': 'Medium', 'medium': 'Medium', 'Medium': 'Medium', 2: 'Medium',
            '3': 'Critical', 'critical': 'Critical', 'Critical': 'Critical', 
            'high': 'Critical', 'High': 'Critical', 3: 'Critical'
        }
        df['priority'] = df['priority'].map(lambda x: priority_map.get(x, 'Medium'))
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna('Unknown')
    
    return df


def preprocess_kaggle(df):
    """Preprocess the Kaggle dataset."""
    print("\n🔧 Preprocessing Kaggle dataset...")
    
    preprocessor = TextPreprocessor()
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')
    
    # Combine subject and description for richer text
    if 'ticket_subject' in df.columns and 'ticket_description' in df.columns:
        df['full_text'] = df['ticket_subject'].fillna('') + ' ' + df['ticket_description'].fillna('')
        df['processed_text'] = df['full_text'].apply(preprocessor.clean_text)
    elif 'subject' in df.columns and 'description' in df.columns:
        df['full_text'] = df['subject'].fillna('') + ' ' + df['description'].fillna('')
        df['processed_text'] = df['full_text'].apply(preprocessor.clean_text)
    
    # Standardize priority
    if 'ticket_priority' in df.columns:
        df['priority'] = df['ticket_priority']
    
    # Standardize department/queue
    if 'ticket_type' in df.columns and 'queue' not in df.columns:
        df['queue'] = df['ticket_type']
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna('Unknown')
        elif df[col].dtype in ['int64', 'float64']:
            df[col] = df[col].fillna(0)
    
    return df


def create_unified_dataset(datasets):
    """Create a unified dataset from all sources."""
    print("\n🔗 Creating unified dataset...")
    
    unified_records = []
    
    for name, df in datasets.items():
        print(f"   Processing {name} dataset ({len(df)} records)")
        
        for _, row in df.iterrows():
            record = {
                'source': name,
                'text': row.get('processed_text', row.get('text', '')),
                'priority': row.get('priority', 'Medium'),
                'queue': row.get('queue', 'General'),
                'type': row.get('type', 'Request'),
                'language': row.get('language', 'en'),
            }
            
            # Add optional fields
            if 'satisfaction_rating' in row:
                record['satisfaction'] = row['satisfaction_rating']
            if 'status' in row:
                record['status'] = row['status']
            if 'answer' in row:
                record['response'] = row['answer']
            
            unified_records.append(record)
    
    unified_df = pd.DataFrame(unified_records)
    
    # Remove empty text records
    unified_df = unified_df[unified_df['text'].str.len() > 10]
    
    print(f"   Created unified dataset with {len(unified_df)} records")
    
    return unified_df


def encode_labels(df):
    """Encode categorical labels for ML training."""
    print("\n🏷️  Encoding labels...")
    
    encoders = {}
    
    for col in ['priority', 'queue', 'type']:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            encoders[col] = {
                'classes': le.classes_.tolist(),
                'mapping': dict(zip(le.classes_, range(len(le.classes_))))
            }
            print(f"   {col}: {len(le.classes_)} classes")
    
    return df, encoders


def split_data(df):
    """Split data into train, validation, and test sets."""
    print("\n✂️  Splitting data...")
    
    # First split: train + val vs test (80/20)
    train_val, test = train_test_split(df, test_size=0.2, random_state=42)
    
    # Second split: train vs val (80/20 of train_val = 64/16 overall)
    train, val = train_test_split(train_val, test_size=0.2, random_state=42)
    
    print(f"   Train: {len(train)} records")
    print(f"   Validation: {len(val)} records")
    print(f"   Test: {len(test)} records")
    
    return train, val, test


def save_processed_data(train, val, test, encoders):
    """Save processed datasets and encoders."""
    print("\n💾 Saving processed data...")
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    
    # Save combined for analytics
    combined = pd.concat([train, val, test])
    combined.to_csv(PROCESSED_DIR / "all_data.csv", index=False)
    
    # Save encoders
    with open(PROCESSED_DIR / "label_encoders.json", 'w') as f:
        json.dump(encoders, f, indent=2)
    
    # Save statistics
    stats = {
        'total_records': len(combined),
        'train_records': len(train),
        'val_records': len(val),
        'test_records': len(test),
        'priority_distribution': combined['priority'].value_counts().to_dict(),
        'queue_distribution': combined['queue'].value_counts().to_dict(),
        'type_distribution': combined['type'].value_counts().to_dict(),
    }
    
    with open(PROCESSED_DIR / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"   Saved to {PROCESSED_DIR}")


def main():
    """Main preprocessing pipeline."""
    print("🎫 Customer Support Tickets - Data Preprocessing")
    print("=" * 50)
    
    # Load raw data
    datasets = load_raw_data()
    
    if not datasets:
        print("❌ No datasets found! Run download.py first.")
        return
    
    # Preprocess each dataset
    processed_datasets = {}
    
    if 'huggingface' in datasets:
        processed_datasets['huggingface'] = preprocess_huggingface(datasets['huggingface'])
    
    if 'kaggle' in datasets:
        processed_datasets['kaggle'] = preprocess_kaggle(datasets['kaggle'])
    
    if 'sample' in datasets:
        # Sample data is already clean
        processed_datasets['sample'] = datasets['sample'].copy()
        processed_datasets['sample']['processed_text'] = processed_datasets['sample']['description']
    
    # Create unified dataset
    unified_df = create_unified_dataset(processed_datasets)
    
    # Encode labels
    unified_df, encoders = encode_labels(unified_df)
    
    # Split data
    train, val, test = split_data(unified_df)
    
    # Save processed data
    save_processed_data(train, val, test, encoders)
    
    print("\n" + "=" * 50)
    print("✨ Preprocessing complete!")
    print("\nNext step: Train models with:")
    print("   python src/models/classifier.py --train")


if __name__ == "__main__":
    main()
