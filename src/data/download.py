"""
Data Download Script
Downloads datasets from Hugging Face and provides instructions for Kaggle dataset.
"""

import os
import json
from pathlib import Path
from datasets import load_dataset
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"


def download_huggingface_dataset():
    """Download the Hugging Face customer support tickets dataset."""
    print("📥 Downloading Hugging Face dataset...")
    print("   Source: Tobi-Bueck/customer-support-tickets")
    
    try:
        # Load the dataset
        dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
        
        # Convert to DataFrame and save
        df = dataset['train'].to_pandas()
        
        output_path = RAW_DIR / "huggingface_tickets.csv"
        df.to_csv(output_path, index=False)
        
        print(f"✅ Downloaded {len(df)} tickets to {output_path}")
        print(f"   Columns: {list(df.columns)}")
        
        # Show sample statistics
        print("\n📊 Dataset Statistics:")
        if 'priority' in df.columns:
            print(f"   Priorities: {df['priority'].value_counts().to_dict()}")
        if 'queue' in df.columns:
            print(f"   Queues: {df['queue'].nunique()} unique departments")
        if 'language' in df.columns:
            print(f"   Languages: {df['language'].value_counts().to_dict()}")
            
        return df
        
    except Exception as e:
        print(f"❌ Error downloading Hugging Face dataset: {e}")
        return None


def download_kaggle_dataset():
    """
    Instructions for downloading the Kaggle dataset.
    Requires Kaggle API credentials.
    """
    output_path = RAW_DIR / "kaggle_tickets.csv"
    
    if output_path.exists():
        print(f"✅ Kaggle dataset already exists at {output_path}")
        return pd.read_csv(output_path)
    
    print("\n📥 Kaggle Dataset Download Instructions:")
    print("=" * 50)
    print("\nOption 1: Using Kaggle CLI (if you have credentials)")
    print("   1. Ensure ~/.kaggle/kaggle.json exists with your API key")
    print("   2. Run: kaggle datasets download -d suraj520/customer-support-ticket-dataset")
    print("   3. Unzip and move the CSV to: data/raw/kaggle_tickets.csv")
    print("\nOption 2: Manual Download")
    print("   1. Visit: https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset")
    print("   2. Click 'Download' button")
    print("   3. Unzip and move the CSV to: data/raw/kaggle_tickets.csv")
    print("=" * 50)
    
    # Try automatic download if kaggle is available
    try:
        import kaggle
        print("\n🔄 Attempting automatic download...")
        kaggle.api.dataset_download_files(
            'suraj520/customer-support-ticket-dataset',
            path=str(RAW_DIR),
            unzip=True
        )
        
        # Find and rename the downloaded file
        for f in RAW_DIR.glob("*.csv"):
            if "support" in f.name.lower() or "ticket" in f.name.lower():
                f.rename(output_path)
                break
        
        if output_path.exists():
            print(f"✅ Downloaded Kaggle dataset to {output_path}")
            return pd.read_csv(output_path)
            
    except ImportError:
        print("\n⚠️  Kaggle package not installed or not configured.")
        print("   Install with: pip install kaggle")
    except Exception as e:
        print(f"\n⚠️  Could not auto-download: {e}")
    
    return None


def create_sample_data():
    """Create sample data for testing if downloads fail."""
    print("\n📝 Creating sample dataset for testing...")
    
    sample_data = {
        'ticket_id': range(1, 101),
        'subject': [
            "Cannot login to my account",
            "Payment failed",
            "Software crashing on startup",
            "Need password reset",
            "Billing question about subscription",
            "Product not working as expected",
            "Network connectivity issues",
            "Request for refund",
            "Account upgrade inquiry",
            "Technical support needed",
        ] * 10,
        'description': [
            "I've been trying to login but keep getting an error message saying invalid credentials.",
            "My payment was declined even though my card works elsewhere. Please help!",
            "The application crashes every time I try to open it. Windows 11 system.",
            "I forgot my password and the reset email isn't coming through.",
            "I was charged twice for my monthly subscription. Please refund one charge.",
            "The product doesn't match the description on the website.",
            "I can't connect to the server. Getting timeout errors.",
            "I want to return this product as it's defective.",
            "How do I upgrade my account to premium?",
            "I need help setting up the software on my Mac.",
        ] * 10,
        'priority': ['Low', 'Medium', 'Critical', 'Low', 'Medium', 
                    'Medium', 'Critical', 'Medium', 'Low', 'Medium'] * 10,
        'queue': ['Customer Service', 'Billing and Payments', 'Technical Support',
                 'Customer Service', 'Billing and Payments', 'Product Support',
                 'IT Support', 'Returns and Exchanges', 'Sales and Pre-Sales',
                 'Technical Support'] * 10,
        'type': ['Problem', 'Incident', 'Incident', 'Request', 'Request',
                'Problem', 'Incident', 'Request', 'Request', 'Request'] * 10,
        'language': ['en'] * 100,
        'status': ['Open', 'Closed', 'In Progress', 'Open', 'Closed'] * 20,
        'satisfaction_rating': [4, 5, 3, 4, 5, 3, 4, 5, 4, 3] * 10,
    }
    
    df = pd.DataFrame(sample_data)
    output_path = RAW_DIR / "sample_tickets.csv"
    df.to_csv(output_path, index=False)
    print(f"✅ Created sample dataset with {len(df)} tickets at {output_path}")
    
    return df


def main():
    """Main download function."""
    print("🎫 Customer Support Tickets - Data Download")
    print("=" * 50)
    
    # Ensure directories exist
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download Hugging Face dataset
    hf_df = download_huggingface_dataset()
    
    # Download/instruct on Kaggle dataset
    kaggle_df = download_kaggle_dataset()
    
    # Create sample data as fallback
    if hf_df is None and kaggle_df is None:
        create_sample_data()
    
    print("\n" + "=" * 50)
    print("✨ Data download complete!")
    print(f"   Raw data directory: {RAW_DIR}")
    print("\nNext step: Run preprocessing with:")
    print("   python src/data/preprocess.py")


if __name__ == "__main__":
    main()
